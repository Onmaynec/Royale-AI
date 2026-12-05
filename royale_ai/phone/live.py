"""Continuous Android vision. No calibration wait, no persistent profile required."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time

from .adb import AdbError
from royale_ai import __version__
from .autocal import LayoutScan, crop, scan_layout, VISION_REVISION


def _write_png(path, frame):
    from .profile import write_image
    write_image(path,frame)


def _same_geometry(a,b,width):
    if a is None or b is None:
        return False
    tolerance=max(2,round(width*.006))
    return all(abs(x-y)<=tolerance
               for ra,rb in zip((a.arena,a.deploy,*a.slots,a.elixir,*a.anchors),
                                (b.arena,b.deploy,*b.slots,b.elixir,*b.anchors))
               for x,y in zip(ra,rb))


def _build_guard(serial,frame,layout):
    """In-memory geometry. Only used after explicit arming."""
    from .profile import Profile, Rect
    from .vision import Scene, Vision
    h,w=frame.shape[:2]
    def rect(r):
        return Rect.parse(r,w,h)
    profile=Profile(path=Path("live"),serial=serial,width=w,height=h,
                    arena=rect(layout.arena),deploy=rect(layout.deploy),
                    slots=tuple(rect(r) for r in layout.slots),
                    anchors=tuple((rect(r),crop(frame,r).copy()) for r in layout.anchors),
                    elixir=rect(layout.elixir),elixir_full=crop(frame,layout.elixir).copy(),
                    cards=(),anchor_threshold=.90,card_threshold=.87,card_margin=.06,
                    automatic=True)

    class Guard(Vision):
        def analyse(self, current):
            if current.shape!=(h,w,3) or not _same_geometry(layout,scan_layout(current).layout,w):
                return Scene((),False,(),None,(),None,None)
            return super().analyse(current)

    return profile,Guard(profile)


def _overlay(frame,scan,status,armed,execute):
    import cv2
    from .cli import _preview_size
    image=frame.copy()
    def outline(r,color,label):
        if r is None:
            return
        x,y,w,h=r
        cv2.rectangle(image,(x,y),(x+w-1,y+h-1),color,2)
        cv2.putText(image,label,(x,max(20,y-5)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,2)
    for i,(r,visible) in enumerate(zip(scan.slots,scan.slot_visible)):
        outline(r,(0,220,0) if visible else (0,180,255),f"{i+1}: {'VISIBLE' if visible else 'UNKNOWN'}")
    outline(scan.elixir,(200,80,200),f"ELIXIR: {scan.level if scan.level is not None else '?'}")
    outline(scan.deploy,(255,190,20),"DEPLOY "+(scan.divider_kind or ""))
    for r in scan.anchors:
        outline(r,(180,200,40),"")
    small=_preview_size(image)
    cv2.rectangle(small,(0,0),(small.shape[1]-1,65),(20,20,20),-1)
    state="ARMED" if armed else "OBSERVE"
    cv2.putText(small,f"{state} | {status}",(8,21),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1)
    cv2.putText(small,f"Elixir: {scan.level if scan.level is not None else '?'} | Slots: {sum(scan.slot_visible)}/4",
                (8,42),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1)
    cv2.putText(small,"A: arm | Q/SPACE: exit" if execute else "Q/SPACE: exit | NO TOUCHES",
                (8,60),cv2.FONT_HERSHEY_SIMPLEX,.38,(255,255,255),1)
    return small


def run_live(args,client,*,clock=time.monotonic,sleep=time.sleep,write_png=_write_png):
    """Run immediately, even in the lobby; inspect every game frame independently."""
    import numpy as np
    from .controller import Controller
    cv2=None
    if not args.headless:
        import cv2
    out=args.output or Path("reports/phone")/datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    window="Royale Phone | LIVE vision"
    start=clock()
    count=0
    captured=0
    latest=None
    ctrl=None
    vision=None
    profile=None
    armed=False
    locked=False
    reason="time_limit"
    previous_state=None
    diagnostics=set()
    timed_samples=0
    last_sample=start
    # Do not keep showing the previous battle when another app is foreground.
    blank=np.zeros((600,300,3),dtype=np.uint8)
    print(f"Vision engine: Royale AI {__version__} / {VISION_REVISION}",flush=True)
    print(f"LiveVision: профиль не нужен. {'A — разрешить касания после проверки.' if args.execute else 'Только наблюдение, без касаний.'}\n"
          f"Можно открыть бой после запуска. Q / SPACE / Ctrl+C — выход. Отчёт: {out}",flush=True)
    try:
        with (out/"events.jsonl").open("x",encoding="utf-8",buffering=1) as log:
            def emit(kind,**extra):
                log.write(json.dumps({"event":kind,"utc":datetime.now(timezone.utc).isoformat(),
                                      "frame":count,**extra},ensure_ascii=False,allow_nan=False)+"\n")
            emit("start",execution_enabled=args.execute,policy="live-visual-v0.3",
                 software_version=__version__,vision_revision=VISION_REVISION)
            if cv2 is not None:
                cv2.namedWindow(window,cv2.WINDOW_AUTOSIZE)
            while clock()-start<args.max_seconds:
                tick=clock()
                count+=1
                frame=None
                error=None
                try:
                    frame=client.capture_game()
                    captured+=1
                    scan=scan_layout(frame)
                except AdbError as exc:
                    error=str(exc)
                    scan=LayoutScan(issues=(error,))
                status=("ADB WAIT" if error else "WAITING FOR BATTLE" if scan.hud_y is None
                        else "CHAT OPEN" if scan.hand_overlay else
                        "PARTIAL HUD" if scan.layout is None else "BATTLE HUD")
                move=None
                scene=None
                if armed:
                    code=None
                    if frame is None or scan.hud_y is None or scan.hand_overlay:
                        # Lost the battle/entered an overlay: explicit new
                        # session required, not blind continuation.
                        code="capture_unavailable" if frame is None else "battle_lost"
                        ctrl.stopped=True
                    elif scan.layout is None:
                        code=ctrl.hold_geometry()
                    else:
                        scene=vision.analyse(frame)
                        if not scene.battle:
                            code=ctrl.hold_geometry()
                        else:
                            code,move=ctrl.consider(scene)
                    if code:
                        status=code.upper()
                        if code=="hold" and scene is not None:
                            if scene.elixir!=10:
                                status="WAIT FULL ELIXIR"
                            elif not all(s.visible for s in scene.slots):
                                status="WAIT CARDS"
                    if ctrl.stopped:
                        locked=True
                        armed=False
                        emit("disarmed",reason=code)
                        print(f"Касания остановлены ({code}). Наблюдение продолжается.",flush=True)
                        move=None
                if locked:
                    status="INPUT LOCKED"
                latest=scan.as_dict()
                if frame is not None:
                    latest["resolution"]=[int(frame.shape[1]),int(frame.shape[0])]
                if scene is not None:
                    latest["pressure"]=scene.pressure
                    latest["lane"]=scene.lane
                emit("frame",capture_ms=round((clock()-tick)*1000),scene=latest,
                     status=status,armed=armed,move=move.as_dict() if move else None)
                # Reserve half the diagnostic budget for time-based samples.
                # A detector stuck on one status must still retain actual battle frames.
                state=("adb" if error else "no_hud" if scan.hud_y is None else
                       "partial" if scan.layout is None else "geometry",
                       tuple(scan.slot_visible),scan.elixir is not None,scan.deploy is not None,len(scan.anchors),scan.hand_overlay,scan.divider_kind)
                new_state=state not in diagnostics and len(diagnostics)<6
                timed=clock()-last_sample>=25 and timed_samples<6
                if frame is not None and (new_state or timed):
                    if new_state:
                        diagnostics.add(state)
                    if timed:
                        timed_samples+=1
                        last_sample=clock()
                    name=f"diagnostics/{count:06d}"
                    try:
                        write_png(out/(name+".png"),frame)
                        (out/(name+".json")).write_text(json.dumps(latest,ensure_ascii=False,indent=2),encoding="utf-8")
                    except (OSError,ValueError) as exc:
                        emit("diagnostic_write_failed",reason=str(exc))
                if frame is not None and args.record_every and count%args.record_every==0:
                    write_png(out/"frames"/f"{count:06d}.png",frame)
                if state!=previous_state or count%10==0:
                    print(f"Кадр {count} | {status} | эликсир={scan.level} | карты={sum(scan.slot_visible)}/4 | арена={scan.divider_kind or '?'}"
                          +(f" | {'; '.join(scan.issues)}" if scan.issues else ""),flush=True)
                    previous_state=state
                if cv2 is not None:
                    cv2.imshow(window,_overlay(frame if frame is not None else blank,scan,status,armed,args.execute))
                    key=cv2.waitKey(1)&0xff
                    if key in (ord("q"),ord("Q"),32,27) or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:
                        reason="user_stop"
                        break
                    if key in (ord("a"),ord("A")) and args.execute and not armed and not locked:
                        if frame is not None and scan.layout is not None and scan.level is not None and all(scan.slot_visible):
                            profile,vision=_build_guard(client.serial,frame,scan.layout)
                            test=vision.analyse(frame)
                            if test.battle and all(s.visible for s in test.slots):
                                ctrl=Controller(profile,confirm_timeout=12.)
                                armed=True
                                emit("armed")
                                print("Касания разрешены. Тестовая политика ждёт подтверждённых четырёх слотов и 10/10 эликсира.",flush=True)
                                continue
                        print("Касания пока недоступны: наблюдение продолжается.",flush=True)
                if armed and move is not None and status=="READY":
                    if ctrl.actions>=args.max_actions:
                        reason="action_limit"
                        break
                    emit("dispatch_attempt",move=move.as_dict())
                    result=ctrl.dispatch(client,vision,move)
                    emit("dispatch_"+result,move=move.as_dict())
                    print(f"{result}: {move.card} -> {move.deploy}",flush=True)
                elif armed and status=="CONFIRMED":
                    emit("placement_confirmed",move=move.as_dict() if move else None)
                sleep(max(0,args.interval-(clock()-tick)))
            emit("end",reason=reason)
    except KeyboardInterrupt:
        reason="interrupted"
    except BaseException as exc:
        reason=f"error: {type(exc).__name__}: {exc}"
        raise
    finally:
        if cv2 is not None:
            cv2.destroyAllWindows()
        summary={"software_version":__version__,"vision_revision":VISION_REVISION,"frames":count,"captured_frames":captured,"actions_sent":ctrl.actions if ctrl else 0,
                 "placements_confirmed":ctrl.confirmed if ctrl else 0,"stop_reason":reason,
                 "pending_unconfirmed":ctrl is not None and ctrl.pending is not None,
                 "execution_locked":locked,"policy":"live-visual-v0.3","last_scene":latest,
                 "scope":"live visual prototype, no PPO inference"}
        (out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Остановлено: {reason}. Кадров: {captured}. Диагностика: {out/'diagnostics'}",flush=True)
    return 0
