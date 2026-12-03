"""Resolve the subject and exact operands of the current editing instruction."""

from dataclasses import dataclass, field
from decimal import Decimal
import re

from studio_clip_archive import clip_records


SHOT_TOOLS = {
    "update_shot", "remove_shot", "move_shot", "assign_candidate", "select_range",
    "trim_shot", "clear_pick", "lock_shot", "search_shot", "refine_shot", "review_shot",
}
CLIP_TOOLS = {
    "move_video_clip", "trim_video_clip", "trim_clip_relative", "split_video_clip",
    "remove_video_clip", "rename_video_clip", "refine_sequence_clip", "review_sequence_clip",
}
# Linked placements share the storyboard archive. The placement operations still
# address the clip, while name, source selection, and review address the shot.
LINKED_CLIP_TOOLS = {"move_video_clip", "trim_clip_relative", "split_video_clip", "remove_video_clip"}
PAST = re.compile(r"(?:刚才|上次|上一轮)(?:处理|改|剪|移|的|那|这).{0,8}(?:段|镜头|片段)|^(?:请|帮我)?再(?:短|剪短|剪掉|往|移)")
CURRENT = re.compile(r"(?:这|当前|选中)(?:一|个|的)?(?:段|分镜|镜头|片段)")
ARCHIVE = re.compile(r"(?:依据|根据|按照|按|用|遵照|引用).{0,30}(?:归档|历史)(?:.{0,10}(?:决议|决定|原话|记录))?")
CODE = re.compile(r"代号\s*([A-Za-z][A-Za-z0-9_-]{0,31})", re.I)
MESSAGE = re.compile(r"\b([1-9]\d{0,15}:(?:user|assistant))\b")
RANGE = re.compile(r"(?<![\d.])([0-9]+(?:\.[0-9]+)?)\s*(?:秒|s)?\s*(?:至|到|[-–—~～])\s*([0-9]+(?:\.[0-9]+)?)\s*(?:秒|s\b)", re.I)
RENAME = re.compile(r"(?:名称(?:改成|改为)|改名(?:为|成)?|重命名(?:为|成)?|(?:标题|名字)(?:改为|改成|设为))\s*[：:]?\s*(?:[「“\"『`](.*?)[」”\"』`]|([^，。；、,;\n]+))")
PICK = re.compile(r"(?:选用|选择|用|选)\s*(?:证据标签为\s*)?[「“\"『`]?([\w\-]+?)[」”\"』`]?\s*(?:的)?候选")
ORDINAL = re.compile(r"第\s*([一二三四五六七八九十\d]+)\s*([个条号支]?)(轨道片段|片段|分镜|镜头|镜|段)?")
RELATIVE_CUT = re.compile(r"(开头|片头|头部|入点|结尾|片尾|尾部|出点)(?:再)?(?:剪掉|裁掉|截掉|减掉)\s*([0-9]+(?:\.[0-9]+)?)\s*秒")
MULTIPLE = re.compile(r"和|以及|还有|与|、|及|分别|两个|两条|两段|全部|所有|多选|\band\b")
EXPLICIT_SUBJECT = re.compile(
    r"(?:把|将|给)\s*(.+?)(?:改名|重命名|裁剪|裁到|剪短|移动|移到|删除|移除|选片|复核|精调)")


def _target(record):
    return {key: record[key] for key in ("id", "kind", "object_id", "name", "clip_id")}


def _ordinal(value):
    if value.isascii():
        return int(value)
    digits = "零一二三四五六七八九"
    tens, marker, ones = value.partition("十")
    if not marker:
        return digits.index(tens) if len(tens) == 1 else 0
    return (digits.index(tens) if tens else 1) * 10 + (digits.index(ones) if ones else 0) if len(tens) <= 1 and len(ones) <= 1 else 0


def _id_mention(text, row):
    typed = "分镜|镜头|shot" if row["kind"] == "shot" else "轨道片段|片段|clip"
    return re.search(rf"(?:\bID|{typed})\s*[:：#]?\s*{re.escape(row['object_id'])}(?![\w-])", text, re.I)


def _names(instruction, records):
    # Exclude the rename value so a proposed title matching another object
    # cannot turn a single-object command into an accidental batch.
    scope = RENAME.sub("", instruction)
    found = {}
    for row in records.values():
        name = row["name"]
        id_hit = _id_mention(scope, row)
        if id_hit or row["id"] in scope:
            found[row["id"]] = (row, id_hit.start() if id_hit else scope.find(row["id"]))
            continue
        if not name:
            continue
        pattern = re.escape(name)
        if name.isascii():
            pattern = rf"(?<![A-Za-z0-9_-]){pattern}(?![A-Za-z0-9_-])"
        hit = re.search(pattern, scope, re.I)
        if hit:
            prefix = scope[:hit.start()]
            if (re.search(r"(?:分镜|镜头)[\s「“\"：:]*$", prefix) and row["kind"] != "shot"
                    or re.search(r"(?:轨道片段|独立片段)[\s「“\"：:]*$", prefix) and row["kind"] != "clip"):
                continue
            found[row["id"]] = (row, hit.start())
    # When one name is wholly contained in a longer name at the same position,
    # treat the longest literal as the reference.
    return [row for row, position in found.values() if not any(
        other["name"] != row["name"] and row["name"] in other["name"]
        and start <= position < start + len(other["name"]) for other, start in found.values())]


class BindingError(ValueError):
    def __init__(self, actual_type, operations, retryable):
        label = {"shot": "分镜", "clip": "独立轨道片段", "missing": "不存在"}[actual_type]
        message = f"对象实际类型为{label}，未通过本轮绑定。可用操作：{', '.join(operations) or '只读查证'}。"
        super().__init__(message + ("可以按已绑定编号重试。" if retryable else "请先确认目标。"))
        self.details = {"actual_type": actual_type, "available_operations": operations, "retryable": retryable}


@dataclass
class EditBasis:
    targets: list[dict] = field(default_factory=list)
    state: str = "project"
    reason: str = ""
    values: dict = field(default_factory=dict)
    sources: list[dict] = field(default_factory=list)

    def prompt(self, version):
        return {"binding": self.state, "targets": self.targets, "revision": version,
                "values": self.values, "sources": self.sources}

    def eligible(self, name):
        if name in SHOT_TOOLS:
            return any(target["kind"] == "shot" for target in self.targets)
        if name in CLIP_TOOLS:
            return any(target["clip_id"] and (target["kind"] == "clip" or name in LINKED_CLIP_TOOLS)
                       for target in self.targets)
        return True

    def validate(self, name, args, records, available):
        kind = "shot" if name in SHOT_TOOLS else "clip" if name in CLIP_TOOLS else None
        if kind:
            field = "shot_id" if kind == "shot" else "clip_id"
            key = getattr(args, field)
            actual = next((record for record in records.values() if key in (record["object_id"], record["clip_id"])), None)
            allowed = [target["object_id"] if kind == "shot" else target["clip_id"] for target in self.targets
                       if (target["kind"] == kind or (kind == "clip" and name in LINKED_CLIP_TOOLS))]
            if not actual or key not in allowed:
                ops = [op for op in available if op in SHOT_TOOLS | CLIP_TOOLS]
                raise BindingError((actual or {}).get("kind", "missing"), ops, bool(self.targets and ops))
        if name in {"reorder_shots", "connect_shots"}:
            bound_shots = {target["object_id"] for target in self.targets if target["kind"] == "shot"}
            changed = set(args.shot_ids) if name == "reorder_shots" else {args.from_id, args.to_id} - {"@start", "@end"}
            if not changed <= bound_shots:
                raise ValueError("顺序操作引用了本轮未绑定的镜头")
        if "range" in self.values and name in {"trim_shot", "select_range", "trim_video_clip", "trim_clip_relative",
                                                "assign_candidate", "refine_shot", "refine_sequence_clip", "insert_media_clip",
                                                "insert_candidate_clip"}:
            bounds = getattr(args, "start", None), getattr(args, "end", None)
            if None in bounds or [Decimal(str(x)) for x in bounds] != [Decimal(x) for x in self.values["range"]]:
                raise ValueError("入点或出点与已核对的原话不一致。请使用 execution_basis 中的原片范围重试。")
        if "title" in self.values and name in {"update_shot", "rename_video_clip"}:
            title = args.changes.title if name == "update_shot" else args.title
            if title != self.values["title"] or name == "update_shot" and set(args.changes.model_fields_set) != {"title"}:
                raise ValueError("名称与已核对的原话不一致，或附带了未授权的分镜字段。请按 execution_basis 重试。")
        if "relative_trim" in self.values and name == "trim_clip_relative":
            expected = self.values["relative_trim"]
            if args.edge != expected["edge"] or Decimal(str(args.delta_seconds)) != Decimal(expected["delta_seconds"]):
                raise ValueError("切点方向或时长与已核对的原话不一致。请按 execution_basis 重试。")


def resolve_targets(project, instruction, focus_shot, workspace, grants):
    records = clip_records(project)
    rows = list(records.values())
    basis = EditBasis()
    relevant = grants & (SHOT_TOOLS | CLIP_TOOLS | {"connect_shots", "reorder_shots"})
    wants_object = relevant - {"search_shot"} or bool(CURRENT.search(instruction) or PAST.search(instruction))
    if not relevant:
        return basis
    named = _names(instruction, records)
    if relevant & {"move_shot", "move_video_clip"} and re.search(r"之前|前面|之后|后面", instruction):
        subject = re.split(r"移(?:动)?(?:到|至)|挪到|放到|排到", instruction, maxsplit=1)[0]
        if subject != instruction and (moving := _names(subject, records)):
            named = moving
    ordinals = [(match[1], match[3]) for match in ORDINAL.finditer(instruction)
                if match[3] or (match[2] and wants_object and not re.match(r"\s*(?:检索)?候选", instruction[match.end():]))]
    if ordinals:
        shots = [row for row in rows if row["kind"] == "shot"]
        placements = sorted((row for row in rows if row["placement"]), key=lambda row: (
            row["placement"]["at"], row["placement"]["track"], row["object_id"]))
        for value, kind in ordinals:
            choices = placements if kind in {"轨道片段", "片段", "段"} else shots
            n = _ordinal(value)
            if not 1 <= n <= len(choices):
                return EditBasis(state="ambiguous", reason="指定的分镜或片段序号不存在，请确认目标。")
            named.append(choices[n - 1])
    selected = workspace.get("selected_clip_ids", [])
    focused = [row for row in rows if row["kind"] == "shot" and row["object_id"] == focus_shot]
    storyboard_reference = re.search(r"(?:当前|选中)(?:的)?(?:分镜|镜头)", instruction)
    current = focused if storyboard_reference or not selected else [row for row in rows if row["clip_id"] in selected]
    previous = project.get("last_clip_commit") or {}
    last = [records[key] for key, record in previous.get("targets", {}).items() if record and records.get(key) == record]
    if (previous.get("task_id") != project.get("active_task_id")
            or previous.get("seq", 0) < (project.get("task_candidate_floor") or 0)
            or len(last) != len(previous.get("targets", {}))):
        last = []
    past, here = PAST.search(instruction), CURRENT.search(instruction)
    if named:
        unique = {row["id"]: row for row in named}
        duplicate = len({row["name"].casefold() for row in unique.values()}) < len(unique)
        ids_explicit = all(_id_mention(instruction, row) or row["id"] in instruction for row in unique.values())
        selected_named = "选中" in instruction and set(unique) == {row["id"] for row in current}
        if (len(unique) > 1 and (duplicate and not (ordinals or ids_explicit or selected_named)
                                or not (MULTIPLE.search(instruction) or len(ordinals) > 1))
                or past and here and {row["id"] for row in last} != {row["id"] for row in current}):
            return EditBasis(state="ambiguous", reason="对象名称重复或指代冲突，请提供具体编号或明确多选。")
        chosen = list(unique.values())
    elif past or here:
        chosen = last if past else current
        if past and len(chosen) > 1 and not MULTIPLE.search(instruction):
            chosen = []
        if past and here and {row["id"] for row in last} != {row["id"] for row in current}:
            chosen = []
    elif re.search(r"(?:全部|所有)(?:的)?(?:分镜|镜头)", instruction):
        chosen = [row for row in rows if row["kind"] == "shot"]
    elif wants_object:
        unknown = EXPLICIT_SUBJECT.search(instruction)
        explicit_id = re.search(r"\bID\s*[:：#]?\s*[A-Za-z0-9_-]+", RENAME.sub("", instruction))
        chosen = current if (not explicit_id and (not unknown or unknown[1].strip() in {"我", "我们"})
                             and (not selected or len(current) == len(selected))) else []
    else:
        chosen = []
    if chosen:
        basis.targets = [_target(row) for row in chosen]
        basis.state = "bound"
    elif wants_object and not grants & {"add_shot", "insert_media_clip", "insert_candidate_clip", "plan_timeline", "fill_timeline",
                                        "move_video_clip"} - relevant:
        # Track configuration uses project scope when it doesn't ask to move a clip.
        if relevant == {"move_video_clip"} and grants & {"add_video_track", "remove_video_track"} and not (past or here):
            return basis
        basis.state, basis.reason = "ambiguous", "没能唯一确认剪辑对象，请选中片段或提供分镜/轨道片段名称和编号。"
    return basis


def collect_values(basis, text, reference, grants, *, archive=False):
    values = {}
    cuts = grants & {"trim_shot", "select_range", "trim_video_clip", "insert_media_clip"}
    rename = grants & {"update_shot", "rename_video_clip"}
    assign = grants & {"assign_candidate", "insert_candidate_clip"}
    matches = list(RANGE.finditer(text)) if cuts else []
    match = matches[0] if len(matches) == 1 else None
    if match:
        values["range"] = [match[1], match[2]]
    elif len(matches) > 1:
        return False
    if "trim_clip_relative" in grants and (match := RELATIVE_CUT.search(text)):
        is_start = match[1] in {"开头", "片头", "头部", "入点"}
        values["relative_trim"] = {"edge": "start" if is_start else "end",
                                   "delta_seconds": match[2] if is_start else "-" + match[2]}
    if rename:
        titles = {(match[1] or match[2]).strip() for match in RENAME.finditer(text)}
        if len(titles) > 1:
            return False
        if titles:
            values["title"] = titles.pop()
    if assign and (match := PICK.search(text)):
        if match[1] not in {"实际", "真实", "指定", "该", "这个", "哪个", "其中", "的"}:
            values["candidate"] = match[1]
    if archive and not values:
        return False
    if any(key in basis.values and value != basis.values[key] for key, value in values.items()):
        return False
    if values:
        basis.values.update(values)
        basis.sources.append(reference)
    return True
