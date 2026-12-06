"""Локальный размеченный корпус. Никакого ADB, загрузки или авторазметки."""
from __future__ import annotations

import hashlib
import math
import json
import re
from collections import defaultdict, Counter
from pathlib import Path, PurePosixPath
from .images import MAX_IMAGE_BYTES, decode_image
from .perception import FIELDS, SCREEN_KINDS, TemporalTracker, inspect_frame
from .vision_settings import DEFAULT_SETTINGS, VISION_REVISION
from .profiling import StageProfiler

MAX_MANIFEST_BYTES=8*1024*1024
MAX_FRAMES=4096
MAX_BYTES=2*1024**3
MAX_SLICES=128
SUFFIXES={".png",".jpg",".jpeg",".webp"}
SPLITS={"dev","test"}
PROVENANCE={"synthetic","own_authorized"}
IDENTIFIER=re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
SHA256=re.compile(r"^[a-f0-9]{64}$")


def _relative_image(name):
    if not isinstance(name,str) or not name or "\\" in name or ":" in name:
        raise ValueError("Недопустимый путь кадра.")
    path=PurePosixPath(name)
    if path.is_absolute() or any(p in {"",".",".."} for p in name.split("/")) or path.suffix.lower() not in SUFFIXES:
        raise ValueError("Недопустимый относительный путь кадра.")
    return path


def _safe_file(root,name):
    path=_relative_image(name)
    actual=root
    for part in path.parts:
        actual=actual/part
        if actual.is_symlink():
            raise ValueError("Ссылки на файлы корпуса запрещены.")
    if not actual.is_file():
        raise ValueError(f"Файл корпуса не найден: {name}")
    return actual


def _identifier(value):
    return isinstance(value,str) and IDENTIFIER.fullmatch(value) is not None


def _validate_label(field,value):
    if value is None:
        return
    if field in {"hud","geometry",*[f"slot_{i}" for i in range(1,5)]}:
        valid=type(value) is bool
    elif field=="screen":
        valid=isinstance(value,str) and value in SCREEN_KINDS
    elif field=="elixir":
        valid=type(value) is int and 0<=value<=10
    elif field.startswith("cost_"):
        valid=type(value) is int and 1<=value<=10
    elif field.startswith("card_"):
        valid=isinstance(value,str) and 1<=len(value)<=120
    elif field=="overlay":
        valid=isinstance(value,str) and value in {"quick_chat","none","other"}
    elif field=="divider":
        valid=isinstance(value,str) and value in {"water","dark_trench","other"}
    elif field=="timer":
        valid=type(value) is int and 0<=value<=600
    elif field=="battle_mode":
        valid=isinstance(value,str) and value in {"private_training","other","unknown"}
    elif field=="troops":
        def unit(item):
            return (isinstance(item,dict) and set(item)=={"team","kind","x","y"}
                    and item["team"] in ("own","opponent")
                    and (item["kind"] is None or isinstance(item["kind"],str) and 1<=len(item["kind"])<=120)
                    and all(type(item[a]) in (int,float) and math.isfinite(item[a]) and 0<=item[a]<=1 for a in ("x","y")))
        valid=isinstance(value,list) and len(value)<=512 and all(unit(item) for item in value)
    elif field=="tower_health":
        valid=(isinstance(value,list) and len(value)<=6 and all(isinstance(item,dict)
            and set(item)=={"team","tower","hp"} and item["team"] in ("own","opponent")
            and item["tower"] in ("left","right","king") and type(item["hp"]) is int and item["hp"]>=0
            for item in value))
    else:
        valid=False
    if not valid:
        raise ValueError(f"Неверная разметка поля {field}.")


def validate_manifest(data):
    if not isinstance(data,dict) or type(data.get("schema")) is not int or data["schema"]!=1:
        raise ValueError("Неподдерживаемая схема корпуса.")
    rows=data.get("frames")
    if not isinstance(rows,list) or not 1<=len(rows)<=MAX_FRAMES:
        raise ValueError("Некорректное количество кадров корпуса.")
    sessions={}
    hashes={}
    files=set()
    indices=set()
    for row in rows:
        if not isinstance(row,dict):
            raise ValueError("Некорректная запись корпуса.")
        name,session,index,split,source,sha=(row.get(k) for k in ("file","session","index","split","provenance","sha256"))
        if not isinstance(name,str) or not name or name in files or not _identifier(session) or type(index) is not int or index<0:
            raise ValueError("Некорректный или дублированный путь/сеанс/индекс.")
        _relative_image(name)
        if not isinstance(split,str) or split not in SPLITS or not isinstance(source,str) or source not in PROVENANCE or not isinstance(sha,str) or not SHA256.fullmatch(sha):
            raise ValueError("Неверные split, provenance или SHA-256.")
        if (session,index) in indices or (session in sessions and sessions[session]!=(split,source)):
            raise ValueError("Один сеанс нельзя делить между выборками/источниками.")
        if sha in hashes and hashes[sha]!=split:
            raise ValueError("Одинаковый кадр обнаружен в dev и test.")
        files.add(name); indices.add((session,index)); sessions[session]=(split,source); hashes[sha]=split
        labels=row.get("labels")
        if not isinstance(labels,dict) or not set(labels)<=set(FIELDS):
            raise ValueError("Неизвестные поля разметки.")
        for field,value in labels.items():
            _validate_label(field,value)
        if "arena" in row and not _identifier(row["arena"]):
            raise ValueError("Недопустимый идентификатор арены.")
        if "scenario" in row and not _identifier(row["scenario"]):
            raise ValueError("Недопустимый сценарий.")
    return sorted(rows,key=lambda r:(r["session"],r["index"]))


def _read_bounded(path,limit):
    with path.open("rb") as stream:
        raw=stream.read(limit+1)
    if len(raw)>limit or not raw:
        raise ValueError(f"Недопустимый размер файла: {path.name}")
    return raw


def initialise(root,*,session,split,authorized):
    """Create unlabeled manifest; the operator manually supplies ground truth."""
    if not authorized:
        raise ValueError("Подтвердите право локально использовать эти изображения: --authorized.")
    root=Path(root).resolve()
    if not root.is_dir() or not _identifier(session) or split not in SPLITS:
        raise ValueError("Неверная папка, сеанс или выборка.")
    destination=root/"manifest.json"
    if destination.exists():
        raise ValueError("Манифест уже существует; не перезаписывается.")
    paths=[]
    for i,path in enumerate(root.rglob("*")):
        if i>=16384:
            raise ValueError("Слишком много объектов в папке корпуса.")
        if not path.is_symlink() and path.is_file() and path.suffix.lower() in SUFFIXES:
            paths.append(path)
            if len(paths)>MAX_FRAMES:
                raise ValueError("Слишком много кадров.")
    frames=[]
    total=0
    for index,path in enumerate(sorted(paths)):
        name=path.relative_to(root).as_posix()
        raw=_read_bounded(_safe_file(root,name),MAX_IMAGE_BYTES)
        total+=len(raw)
        if total>MAX_BYTES:
            raise ValueError("Превышен лимит корпуса.")
        frames.append({"file":name,"session":session,"index":index,"split":split,
            "provenance":"own_authorized","sha256":hashlib.sha256(raw).hexdigest(),"labels":{}})
    data={"schema":1,"frames":frames}
    validate_manifest(data)
    with destination.open("x",encoding="utf-8") as stream:
        json.dump(data,stream,ensure_ascii=False,indent=2,allow_nan=False)
    return destination


def _known(field,value):
    return value is not None and not (field in {"screen","battle_mode"} and value=="unknown")


class FieldMetrics:
    def __init__(self):
        self.labelled=self.known_truth=self.predicted=self.correct=self.abstentions=self.false_assertions=0
        self.tp=self.tn=self.fp=self.fn=0
        self.abs_error=0.
        self.numeric_pairs=0
        self.confusion=Counter()

    def add(self,field,expected,predicted):
        self.labelled+=1
        if not _known(field,expected):
            self.false_assertions+=int(_known(field,predicted))
            return
        self.known_truth+=1
        known=_known(field,predicted)
        self.predicted+=int(known)
        self.abstentions+=int(not known)
        self.correct+=int(known and predicted==expected)
        if field in {"hud","geometry",*[f"slot_{i}" for i in range(1,5)]}  :
            self.tp+=int(expected is True and predicted is True)
            self.tn+=int(expected is False and predicted is False)
            self.fp+=int(expected is False and predicted is True)
            self.fn+=int(expected is True and predicted is not True)
        if field in {"screen","divider","overlay"}:
            self.confusion[(str(expected),str(predicted))]+=1
        if field in {"elixir","timer",*[f"cost_{i}" for i in range(1,5)]} and known:
            self.abs_error+=abs(expected-predicted)
            self.numeric_pairs+=1

    def report(self):
        def ratio(a,b):
            return round(a/b,6) if b else None
        return {"labelled":self.labelled,"known_truth":self.known_truth,"predicted":self.predicted,
            "correct":self.correct,"abstentions":self.abstentions,"false_assertions_on_unknown":self.false_assertions,
            "coverage":ratio(self.predicted,self.known_truth),"accuracy":ratio(self.correct,self.known_truth),
            "selective_accuracy":ratio(self.correct,self.predicted),
            "tp":self.tp,"tn":self.tn,"fp":self.fp,"fn":self.fn,
            "precision":ratio(self.tp,self.tp+self.fp),"recall":ratio(self.tp,self.tp+self.fn),
            "mae":ratio(self.abs_error,self.numeric_pairs),
            "confusion":[{"truth":a,"prediction":b,"count":n} for (a,b),n in sorted(self.confusion.items())]}


def _reject_constant(value):
    raise ValueError(f"Недопустимая JSON-константа: {value}")


def evaluate(manifest,*,split="test",settings=DEFAULT_SETTINGS,include_rows=False):
    if split not in SPLITS:
        raise ValueError("Выберите dev или test.")
    manifest=Path(manifest)
    if manifest.is_symlink():
        raise ValueError("Манифест-ссылка запрещён.")
    data=json.loads(_read_bounded(manifest,MAX_MANIFEST_BYTES),parse_constant=_reject_constant)
    rows=validate_manifest(data)
    selected=[r for r in rows if r["split"]==split]
    if not selected:
        raise ValueError("В выбранной выборке нет кадров.")
    profiler=StageProfiler()
    tracker=TemporalTracker()
    totals=defaultdict(FieldMetrics)
    slices=defaultdict(lambda:defaultdict(FieldMetrics))
    coverage=Counter()
    sources=Counter()
    observations=[]
    stable=labels_count=0
    for row in selected:
        path=_safe_file(manifest.parent.resolve(),row["file"])
        with profiler.measure("read"):
            raw=_read_bounded(path,MAX_IMAGE_BYTES)
            if hashlib.sha256(raw).hexdigest()!=row["sha256"]:
                raise ValueError(f"SHA-256 не совпадает: {row['file']}")
        with profiler.measure("decode"):
            frame=decode_image(raw)
        profiler.input(len(raw),frame.shape[0]*frame.shape[1])
        if profiler.input_bytes>MAX_BYTES:
            raise ValueError("Превышен лимит корпуса.")
        with profiler.measure("analysis"):
            scan,obs=inspect_frame(frame,settings=settings,tracker=tracker,session=row["session"],index=row["index"])
        pred=obs["fields"]
        stable+=int(obs["temporal"]["stable_geometry"])
        sources[row["provenance"]]+=1
        for field,value in pred.items():
            coverage[field]+=int(_known(field,value))
        labels_count+=len(row["labels"])
        with profiler.measure("metrics"):
            keys=(f"source:{row['provenance']}",f"resolution:{frame.shape[1]}x{frame.shape[0]}",
                  f"arena:{row.get('arena','unspecified')}",f"scenario:{row.get('scenario','unspecified')}")
            for field,value in row["labels"].items():
                totals[field].add(field,value,pred[field])
                for key in keys:
                    if key not in slices and len(slices)>=MAX_SLICES:
                        raise ValueError("Слишком много групп оценки; объедините сценарии.")
                    slices[key][field].add(field,value,pred[field])
            if include_rows:
                observations.append({"file":row["file"],"session":row["session"],"index":row["index"],
                    "provenance":row["provenance"],"labels":row["labels"],"observation":obs})
    result={"schema":1,"vision_revision":VISION_REVISION,"settings":settings.as_dict(),
        "split":split,"frames":len(selected),"sources":dict(sources),"label_count":labels_count,
        "stable_frames":stable,"field_availability":{k:{"known":coverage[k],"total":len(selected)} for k in FIELDS},
        "metrics":{k:v.report() for k,v in sorted(totals.items())},
        "slices":{k:{f:v.report() for f,v in sorted(m.items())} for k,m in sorted(slices.items())},
        "profiling":profiler.report(),"execution_allowed":False,
        "claim":"Synthetic metrics are not real-game accuracy; unlabelled fields have no accuracy."}
    if include_rows:
        result["rows"]=observations
    return result


def write_report(destination,report):
    destination=Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open("x",encoding="utf-8") as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False)
