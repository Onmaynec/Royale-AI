"""CLI and PC preview for the Android USB workflow."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
import uuid

from .adb import AdbClient, GAME_PACKAGE, find_adb

DEFAULT_PROFILE = Path("data/phone/profile.json")
DEFAULT_AUTO_PROFILE = Path("data/phone/auto_profile.json")


def register(sub):
    phone = sub.add_parser("phone", help="Android USB: захват, калибровка и визуальный агент")
    phone.add_argument("--adb", help="Путь к adb.exe (или переменная ROYALE_ADB)")
    phone.add_argument("--serial", help="Ожидаемый serial единственного USB-устройства")
    commands = phone.add_subparsers(dest="phone_command", required=True)
    commands.add_parser("doctor", help="Проверить ADB и активное приложение")
    commands.add_parser("version", help="Фактически загруженная версия и пути модулей (без ADB)")
    replay = commands.add_parser("replay", help="Проверить сохранённые снимки/ZIP без телефона")
    replay.add_argument("source", type=Path, nargs="?", default=Path("reports/phone"))
    replay.add_argument("--report", type=Path, help="Сохранить JSON с наблюдениями и профилированием")
    synth=commands.add_parser("corpus-synthetic",help="Создать искусственный офлайн-корпус")
    synth.add_argument("output",type=Path)
    init=commands.add_parser("corpus-init",help="Создать пустую разметку собственных разрешённых кадров")
    init.add_argument("root",type=Path)
    init.add_argument("--session",required=True)
    init.add_argument("--split",choices=("dev","test"),required=True)
    init.add_argument("--authorized",action="store_true",help="Подтверждаю право локального использования кадров")
    evaluation=commands.add_parser("evaluate-vision",help="Независимо проверить размеченный корпус (без ADB)")
    evaluation.add_argument("manifest",type=Path)
    evaluation.add_argument("--split",choices=("dev","test"),default="test")
    evaluation.add_argument("--output",type=Path)
    evaluation.add_argument("--include-rows",action="store_true")
    evaluation.add_argument("--settings",type=Path,help="Локальные исследовательские пороги JSON")
    cap = commands.add_parser("capture", help="Сохранить PNG текущего игрового экрана")
    cap.add_argument("--output", type=Path)
    cal = commands.add_parser("calibrate", help="Автоматически определить интерфейс боя")
    cal.add_argument("--profile", type=Path)
    cal.add_argument("--manual", action="store_true", help="Старая ручная калибровка (опционально)")
    cal.add_argument("--timeout", type=float, default=60.)
    samples = commands.add_parser("sample", help="Добавить образцы видимых карт")
    samples.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    samples.add_argument("--image", type=Path, help="Снимок из phone capture; иначе новый кадр с телефона")
    run = commands.add_parser("run", help="Запустить распознавание; по умолчанию без касаний")
    run.add_argument("--profile", type=Path, help="Без указания: живое распознавание без профиля")
    run.add_argument("--execute", action="store_true", help="Заблокирован в v0.7.0: тип боя не подтверждён")
    run.add_argument("--auto-arm", action="store_true", help="Устаревший флаг; отклоняется")
    run.add_argument("--headless", action="store_true", help="Только наблюдение без окна")
    run.add_argument("--interval", type=float, default=.6)
    run.add_argument("--max-seconds", type=float, default=360)
    run.add_argument("--max-actions", type=int, default=100)
    run.add_argument("--record-every", type=int, default=0, help="Сохранять каждый N-й игровой кадр (0=нет)")
    run.add_argument("--output", type=Path, help="Новый каталог с отчётом")
    return phone


def _client(args):
    return AdbClient(find_adb(args.adb), serial=args.serial)


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")


def _preview_size(frame):
    import cv2
    h,w = frame.shape[:2]
    scale = min(1., 900/h, 1100/w)
    return cv2.resize(frame, (round(w*scale),round(h*scale))) if scale < 1 else frame.copy()


def _select(frame, label):
    import cv2
    from .profile import Rect
    small = _preview_size(frame)
    print(f"Выделите: {label}. ENTER — сохранить, ESC — отменить.", flush=True)
    try:
        box = cv2.selectROI("Royale Phone | " + label, small, False, False)
    finally:
        cv2.destroyAllWindows()
    if not box[2] or not box[3]:
        raise ValueError("Калибровка отменена.")
    h,w = frame.shape[:2]
    sx,sy = w/small.shape[1],h/small.shape[0]
    x,y,bw,bh = box
    x1,y1,x2,y2 = round(x*sx),round(y*sy),round((x+bw)*sx),round((y+bh)*sy)
    return Rect.parse([x1,y1,x2-x1,y2-y1],w,h)


def calibrate(client, path: Path):
    from .profile import Profile, save_json, write_image
    from .vision import elixir_segments
    path = path.resolve()
    if path.exists():
        raise ValueError("Профиль уже существует. Выберите новый --profile для повторной калибровки.")
    print("Откройте тренировочный бой на телефоне. Дождитесь 10/10 эликсира.")
    input("ENTER — снять один кадр, затем выделить области на ПК: ")
    frame = client.capture_game()
    h,w = frame.shape[:2]
    if w >= h:
        raise ValueError("Телефон должен быть в портретной ориентации.")
    arena = _select(frame,"1 Arena")
    deploy = _select(frame,"2 Safe own-side ground")
    slots = [_select(frame,f"{3+i} Card {i+1} art") for i in range(4)]
    elixir = _select(frame,"7 Full purple elixir bar")
    anchors = [_select(frame,f"{8+i} Static battle HUD {i+1}") for i in range(2)]
    elixir_segments(elixir.crop(frame))
    # Unique directory: existing calibration assets are never overwritten.
    prefix = "assets-"+uuid.uuid4().hex
    full = f"{prefix}/elixir.png"
    write_image(path.parent/full,elixir.crop(frame))
    data = {"schema":1,"serial":client.serial,"width":w,"height":h,"arena":arena.as_list(),
            "deploy":deploy.as_list(),"slots":[r.as_list() for r in slots],
            "elixir":elixir.as_list(),"elixir_full":full,"anchors":[],"cards":[]}
    for i,r in enumerate(anchors):
        name = f"{prefix}/anchor-{i}.png"
        write_image(path.parent/name,r.crop(frame))
        data["anchors"].append({"rect":r.as_list(),"image":name})
    save_json(path,data)
    try:
        profile = Profile.load(path,require_cards=False)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    print(f"Калибровка сохранена: {path}")
    if input("Добавить образцы четырёх карт с этого же кадра? [y/N]: ").strip().lower() in {"y","yes","д","да"}:
        sample_cards(profile, frame)


def sample_cards(profile, frame):
    import cv2
    from .profile import Profile, save_json, write_image
    from .vision import Vision
    profile.check_frame(frame)
    if min(Vision(profile).anchor_scores(frame)) < profile.anchor_threshold:
        raise ValueError("Кадр не соответствует игровым якорям профиля.")
    data = json.loads(profile.path.read_text(encoding="utf-8-sig"))
    print("Для каждой карты введите название (или ENTER, чтобы пропустить). "
          "Используйте одно и то же название для повторных образцов.")
    old = {x["name"]:x for x in data["cards"]}
    try:
        for i,r in enumerate(profile.slots):
            img = r.crop(frame)
            cv2.imshow(f"Card {i+1}",cv2.resize(img,(250,250)))
            cv2.waitKey(1)
            name = input(f"Карта {i+1}: ").strip()
            cv2.destroyAllWindows()
            if not name:
                continue
            if name in old:
                meta = {k:old[name][k] for k in ("name","cost","role","strength")}
            else:
                cost = int(input("Цена эликсира (1–10): "))
                role = input("Роль (attack / defense / hybrid), ENTER=hybrid: ").strip() or "hybrid"
                strength = float(input("Условная сила (0–1), ENTER=0.5: ").strip() or ".5")
                if not 1<=cost<=10 or role not in {"attack","defense","hybrid"} or not 0<=strength<=1:
                    raise ValueError("Некорректные данные карты.")
                meta = {"name":name,"cost":cost,"role":role,"strength":strength}
                old[name] = meta
            if float(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).std()) < 8:
                raise ValueError("Образец слишком однотонный.")
            filename = f"cards/{uuid.uuid4().hex}.png"
            write_image(profile.path.parent/filename,img)
            data["cards"].append({**meta,"image":filename})
            save_json(profile.path,data)
    finally:
        cv2.destroyAllWindows()
    validated = Profile.load(profile.path,require_cards=False)
    print(f"Сохранено образцов: {len(validated.cards)}, разных карт: {len({x.name for x in validated.cards})}.")


def _overlay(frame, profile, scene, move, status, armed):
    import cv2
    image = frame.copy()
    def outline(r,color):
        cv2.rectangle(image,(r.x,r.y),(r.x+r.w-1,r.y+r.h-1),color,2)
    for (r,_),score in zip(profile.anchors,scene.anchor_scores):
        outline(r,(0,200,0) if score>=profile.anchor_threshold else (0,0,255))
    outline(profile.deploy,(255,190,20))
    outline(profile.elixir,(200,80,200))
    for slot in scene.slots:
        r = profile.slots[slot.index]
        outline(r,(0,200,0) if slot.visible else (0,0,255))
        # OpenCV built-in font is ASCII only; full names remain in console and JSON.
        name = slot.card.name if slot.card else "VISUAL SLOT" if slot.visible else "UNKNOWN"
        name = name.encode("ascii","replace").decode()
        confidence = f" {slot.score:.2f}" if slot.card else ""
        cv2.putText(image,f"{slot.index+1}: {name}{confidence}",(r.x,max(20,r.y-7)),
                    cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),2)
    if move:
        cv2.circle(image,move.deploy,13,(0,255,255),3)
    small = _preview_size(image)
    cv2.rectangle(small,(0,0),(small.shape[1]-1,65),(20,20,20),-1)
    cv2.putText(small,("ARMED" if armed else "OBSERVE")+f" | {status} | elixir={scene.elixir}",
                (8,21),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1)
    cv2.putText(small,"A: arm (if enabled)   SPACE/Q: stop", (8,44),
                cv2.FONT_HERSHEY_SIMPLEX,.44,(255,255,255),1)
    return small


def run_loop(args, client):
    import math
    from .perception import require_observation_only
    require_observation_only(args.execute,client=client)
    if args.execute and args.headless:
        raise ValueError("Режим касаний требует окна предпросмотра; Q/SPACE — стоп.")
    if getattr(args,"auto_arm",False):
        raise ValueError("--auto-arm отключён: требуется ручное подтверждение в окне.")
    if (not math.isfinite(args.interval) or not .25<=args.interval<=5 or
        not math.isfinite(args.max_seconds) or not 1<=args.max_seconds<=1800 or
        not 1<=args.max_actions<=500 or args.record_every<0):
        raise ValueError("Недопустимый интервал, лимит времени, действий или записи.")
    if args.profile is None:
        from .live import run_live
        return run_live(args, client)
    import cv2
    from .controller import Controller, plan_move
    from .session import SessionRuntime, SessionStorage, SessionStop, emit_event, exit_status
    from .profile import Profile, write_image, save_json
    from .vision import Vision
    profile = Profile.load(args.profile)
    if profile.serial != client.serial:
        raise ValueError("Профиль относится к другому телефону.")
    vision = Vision(profile)
    if args.execute and not profile.automatic and len({x.name for x in profile.cards}) < 8:
        raise ValueError("Для касаний требуются образцы всех восьми карт вашей колоды.")
    ctrl = Controller(profile)
    policy_name = "visual-slot-v0.2" if profile.automatic else "baseline-v0.1"
    out = args.output or Path("reports/phone")/stamp()
    out.mkdir(parents=True,exist_ok=False)
    start = time.monotonic()
    armed = False
    count = 0
    status = "observe"
    reason = "time_limit"
    latest = None
    window = "Royale Phone | vision test"
    print(f"Отчёт: {out}. {'A — разрешить касания.' if args.execute else 'Только наблюдение.'} "
          "Q / SPACE / Ctrl+C — остановка.",flush=True)
    runtime=SessionRuntime(client,None if args.headless else cv2,window,start,args.max_seconds)
    storage=SessionStorage(out)
    try:
        with (out/"events.jsonl").open("x",encoding="utf-8",buffering=1) as log:
            def emit(kind,**extra):
                with runtime.profiler.measure("log"):
                    emit_event(log,count,kind,**extra)
            emit("start",execution_enabled=args.execute,policy=policy_name)
            if not args.headless:
                cv2.namedWindow(window,cv2.WINDOW_AUTOSIZE)
            while time.monotonic()-start<args.max_seconds:
                storage.check(count)
                tick = time.monotonic()
                with runtime.profiler.measure("capture"):
                    frame = client.capture_game()
                count += 1
                with runtime.profiler.measure("analysis"):
                    scene = vision.analyse(frame)
                latest = scene
                move = plan_move(profile,scene)
                status = "ready" if move else "hold"
                if armed:
                    status, move = ctrl.consider(scene)
                    if ctrl.stopped:
                        reason = status
                        emit("stop",reason=reason)
                        break
                emit("frame",capture_ms=round((time.monotonic()-tick)*1000),
                     scene=scene.as_dict(),status=status,move=move.as_dict() if move else None,armed=armed)
                if args.record_every and count % args.record_every==0 and scene.battle:
                    with runtime.profiler.measure("record"):
                        storage.write(write_image,out/"frames"/f"{count:06d}.png",frame)
                if not args.headless:
                    cv2.imshow(window,_overlay(frame,profile,scene,move,status,armed))
                    ready = scene.battle and scene.elixir is not None and len(scene.slots)==4 and all(s.visible for s in scene.slots)
                    if runtime.confirm_arm(True if ready else None, allowed=args.execute and not armed):
                        armed = True
                        emit("armed",source="keyboard")
                        continue
                if armed and status=="ready" and move:
                    if ctrl.actions >= args.max_actions:
                        reason = "action_limit"
                        break
                    # Log attempt before any tap, including partial ADB failures.
                    emit("dispatch_attempt",move=move.as_dict())
                    result = ctrl.dispatch(client,vision,move,sleep=runtime.pause)
                    emit("dispatch_"+result,move=move.as_dict())
                    print(f"{result}: {move.card} -> {move.deploy}",flush=True)
                elif armed and status=="confirmed":
                    emit("placement_confirmed",move=move.as_dict() if move else None)
                    print(f"Подтверждено размещений: {ctrl.confirmed}",flush=True)
                elif count==1 or count%10==0:
                    print(f"Кадр {count} | бой={scene.battle} | эликсир={scene.elixir} | "
                          f"карты={[s.card.name if s.card else f'слот {s.index+1}' if s.visible else '?' for s in scene.slots]} | {status}",flush=True)
                runtime.pause(max(0,args.interval-(time.monotonic()-tick)))
            emit("end",reason=reason,actions=ctrl.actions,confirmed=ctrl.confirmed)
    except SessionStop as exc:
        reason = str(exc)
    except KeyboardInterrupt:
        reason = "interrupted"
    except BaseException as exc:
        reason = f"error: {type(exc).__name__}: {exc}"
        raise
    finally:
        runtime.close()
        if not args.headless:
            cv2.destroyAllWindows()
        save_json(out/"summary.json",{"frames":count,"actions_sent":ctrl.actions,
                  "placements_confirmed":ctrl.confirmed,"stop_reason":reason,
                  "pending_unconfirmed":ctrl.pending is not None,
                  "policy":policy_name,"scope":"calibrated visual prototype, no PPO inference",
                  "last_scene":latest.as_dict() if latest else None,
                  "profiling":runtime.profiler.report(storage=out),"battle_mode":"unverified","usb_input_allowed":False})
    print(f"Остановлено: {reason}. Отправлено {ctrl.actions}, подтверждено {ctrl.confirmed}.")
    return exit_status(ctrl)


def handle(args):
    action = args.phone_command
    if action=="version":
        from royale_ai import __version__
        from . import autocal, live
        print(json.dumps({"software_version":__version__,"vision_revision":autocal.VISION_REVISION,
                          "autocal_source":str(Path(autocal.__file__).resolve()),
                          "live_source":str(Path(live.__file__).resolve())},ensure_ascii=False,indent=2))
        return 0
    if action=="replay":
        from .replay import replay_cli
        return replay_cli(args.source,report=args.report) if getattr(args,"report",None) else replay_cli(args.source)
    if action=="corpus-synthetic":
        from .synthetic_corpus import build
        print(build(args.output))
        return 0
    if action=="corpus-init":
        from .corpus import initialise
        print(initialise(args.root,session=args.session,split=args.split,authorized=args.authorized))
        return 0
    if action=="evaluate-vision":
        from .corpus import evaluate,write_report
        from .vision_settings import DEFAULT_SETTINGS,load_settings
        settings=load_settings(args.settings) if args.settings else DEFAULT_SETTINGS
        report=evaluate(args.manifest,split=args.split,settings=settings,include_rows=args.include_rows)
        if args.output:
            write_report(args.output,report)
        print(json.dumps({k:v for k,v in report.items() if k not in {"rows","slices"}} if args.output else report,
                         ensure_ascii=False,indent=2,allow_nan=False))
        return 0
    if action=="sample" and args.image:
        from .profile import Profile, read_image
        sample_cards(Profile.load(args.profile,require_cards=False),read_image(args.image))
        return 0
    if action == "run" and getattr(args, "auto_arm", False):
        raise ValueError("--auto-arm отключён: требуется ручное подтверждение.")
    if action=="run":
        from .perception import require_observation_only
        require_observation_only(args.execute)
    client = _client(args)
    if action=="doctor":
        focus = client.foreground_info()
        print(json.dumps({"adb":client.executable,"usb_serial":client.serial,
                          "usb_connected":True,"foreground":focus.package,
                          "foreground_status":focus.status,"foreground_source":focus.source,
                          "game_visible":focus.package==GAME_PACKAGE},ensure_ascii=False,indent=2))
        return 0
    if action=="capture":
        from .profile import write_image
        path = args.output or Path("data/phone/screens")/(stamp()+".png")
        if path.exists():
            raise ValueError("Снимок уже существует.")
        write_image(path,client.capture_game())
        print(path.resolve())
    elif action=="calibrate":
        if args.manual:
            calibrate(client,args.profile or DEFAULT_PROFILE)
        else:
            from .auto_profile import auto_calibrate
            auto_calibrate(client,args.profile or DEFAULT_AUTO_PROFILE,timeout=args.timeout)
    elif action=="sample":
        from .profile import Profile
        profile = Profile.load(args.profile,require_cards=False)
        if profile.serial!=client.serial:
            raise ValueError("Профиль относится к другому телефону.")
        sample_cards(profile,client.capture_game())
    elif action=="run":
        return run_loop(args,client)
    return 0
