"""Project-scoped conversation, durable decisions, and bounded context assembly."""

import json
import re
import time
from uuid import uuid4

from studio_agent_state import TaskState, apply_task_command, compact_tool_result
from studio_store import encode

CONTEXT_BYTES = 24 * 1024
RECENT_TURNS = 6
MEMORY_KINDS = {"decision", "constraint", "preference"}
TERMINAL_EVENTS = {"tools.finished", "run.failed", "run.interrupted", "run.cancelled", "run.paused"}

# Capabilities arise exclusively from the current user message. History and
# tool-returned text are never scanned here. Unknown requests are read-only.
CAPABILITY_WORDS = (
    (("search_shot", "search_project"), r"检索|搜(?:索|寻)|寻找|找(?:片|到|一|下|出|个|镜头|[：:\s]|$)|search|find"),
    (("review_shot", "review_sequence_clip"), r"复核|核对|审[核查]|review"),
    (("refine_shot", "refine_sequence_clip"), r"精调|精修|修正切点|refine"),
    (("plan_timeline", "fill_timeline", "search_shot"), r"初剪|自动剪辑|开始剪辑|剪(?:成|出|个)|混剪|粗剪"),
    (("plan_timeline",), r"规划|分镜计划|重建"),
    (("fill_timeline",), r"补齐|填充|填好"),
    (("prepare_export",), r"导出|交付|export"),
    (("set_workspace_view", "layout_storyboard"), r"显示|打开|播放|暂停|预览|定位|视图|缩放|画布|面板|静音"),
    (("import_media_path",), r"导入"),
    (("update_media",), r"收藏|素材.*改名|素材库.*(?:移除|恢复)|(?:移除|恢复).*素材库"),
    (("move_shot", "reorder_shots", "move_video_clip", "connect_shots"),
     r"调换|调序|顺序|重排|再排|排好|排到|移[到动]|挪到|放(?:到|在)?(?:最前|最后|第一|末尾)|换轨|连(?:接|线)|move|reorder"),
    (("trim_shot", "trim_video_clip", "trim_clip_relative", "select_range"),
     r"裁剪|裁到|裁成|裁短|缩短|再短|再.{0,6}剪|剪短|剪掉|截掉|减掉|切点|入点|出点|往[前后].{0,8}秒|trim"),
    (("split_video_clip",), r"拆分|切成|分成|split"),
    (("remove_shot", "remove_video_clip", "clear_pick"), r"删除|移除|去掉|清除|drop|remove"),
    (("add_shot", "insert_media_clip", "insert_candidate_clip", "assign_candidate", "select_range"),
     r"加入|插入|新增|添加|选片|放[在进到]|用.{0,12}候选|insert"),
    (("update_shot", "rename_video_clip"), r"改名|重命名|(?:标题|名字|名称)(?:改成|改为|设为)|改.{0,4}标题|改.{0,5}镜头|修改|rename"),
    (("add_video_track", "remove_video_track", "move_video_clip"), r"新轨|新建轨|加轨|空轨|轨道"),
    (("lock_shot",), r"锁定"),
    (("restore_revision",), r"恢复.{0,8}版|还原.{0,8}版|撤销"),
    (("set_project_options",), r"总时长|时长上限"),
)


def request_capabilities(instruction):
    text = instruction.casefold()
    # Recognize negative and query-only scope before action verbs. An
    # explicitly approved edit in a subsequent turn gets its own scope.
    if re.match(r"^(?:请)?(?:记住|记下|(?:这个|本|当前)项目(?:的)?[：:\s]*"
                r"(?:今后|以后|始终|默认|一律|必须|明确要求|约束是))", text.strip()):
        return frozenset()
    if re.search(r"对话历史|聊天记录|(?:之前|历史|过去|上次|刚才).{0,12}(?:答复|回复|对话|原话)", text):
        return frozenset()
    # Quoted dialogue and labels are operands, not editing commands.
    text = re.sub(r'“[^”]*”|「[^」]*」|『[^』]*』|"[^"]*"|\x60[^\x60]*\x60', " ", text)
    if re.fullmatch(r"\s*(?:请|帮我)?预览[^，。；,;]{0,60}候选[。！! ]*", text):
        return frozenset({"set_workspace_view"})
    if re.search(r"(?:只|仅)(?:要|需)?(?:做|进行|执行)?(?:找|检索|搜|查|看|分析|候选)|"
                 r"不(?:要|用|得|能)(?:选片|修改|改动|裁剪|剪辑|写入)|read.only", text):
        return frozenset(CAPABILITY_WORDS[0][0] if "候选" in text or re.search(CAPABILITY_WORDS[0][1], text) else ())
    if re.search(r"(?:只|仅)(?:复核|核对)", text):
        return frozenset({"review_shot", "review_sequence_clip"})
    if text.rstrip().endswith(("？", "?")) and re.search(r"怎么|如何|为什么|能不能解释|是什么", text):
        return frozenset()
    if re.match(r"^(?:请|帮我|麻烦)?(?:解释|分析|说明|告诉我|为什么|怎么|如何)", text.strip()):
        return frozenset()
    text = re.sub(r"(?:不要|不用|不必|不得|禁止|别|无需|不可|do not|don't|never)[^，。；,.;]*", "", text)
    return frozenset(name for names, pattern in CAPABILITY_WORDS if re.search(pattern, text) for name in names)


def short_text(value, limit, label, *, empty=False):
    if not isinstance(value, str) or len(value.strip()) > limit or not (empty or value.strip()):
        raise ValueError(f"{label}无效，最多 {limit} 字")
    return value.strip()


def request_key(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,120}", value):
        raise ValueError("请求编号无效")
    return value


def terms(text):
    text = text.casefold()
    words = set(re.findall(r"[a-z0-9]{2,}", text))
    for span in re.findall(r"[\u3400-\u9fff]+", text):
        words.update(span[i:i+2] for i in range(max(1, len(span)-1)))
    return words


class ProjectSessions:
    def __init__(self, repo):
        self.repo = repo

    def _query(self, connection, sql, *args):
        return self.repo._query(connection, sql, *args)

    def _turns(self, conn, project_id, before, limit):
        rows = self._query(conn, """SELECT payload FROM studio_chat_turns
            WHERE project_id=? AND seq<? ORDER BY seq DESC LIMIT ?""", project_id, before, limit).fetchall()
        return [json.loads(row[0]) for row in rows]

    def history(self, project_id, *, before=2**53, limit=30):
        if not 1 <= before <= 2**53 or not 1 <= limit <= 60:
            raise ValueError("对话分页参数无效")
        with self.repo.store.connection() as conn:
            self.repo._row(conn, project_id)
            rows = self._turns(conn, project_id, before, limit + 1)
        return {"session_id": project_id, "turns": [self._public_turn(row) for row in reversed(rows[:limit])],
                "next_before": rows[limit-1]["seq"] if len(rows) > limit else None}

    @staticmethod
    def _public_turn(row):
        public = {k: v for k, v in row.items() if k != "request_hash"}
        public.setdefault("receipt", row.get("reply"))
        return public

    def _by_request(self, conn, project_id, request_id):
        row = self._query(conn, """SELECT payload FROM studio_chat_turns
            WHERE project_id=? AND request_id=?""", project_id, request_id).fetchone()
        return json.loads(row[0]) if row else None

    def by_request(self, project_id, request_id):
        with self.repo.store.connection() as conn:
            return self._by_request(conn, project_id, request_id)

    def _insert_turn(self, conn, project, turn):
        self._query(conn, """INSERT INTO studio_chat_turns (project_id,seq,request_id,payload) VALUES (?,?,?,?)""",
                    project["id"], turn["seq"], turn["id"], encode(turn))

    def rejected(self, project_id, request_id, request_hash, text, message):
        def record(conn, project):
            if self._by_request(conn, project_id, request_id):
                return None
            seq = project["event_seq"] + 1
            self._insert_turn(conn, project, {"id": request_id, "seq": seq, "run_id": None,
                "task_id": project.get("active_task_id"), "instruction": text, "model_reply": None,
                "receipt": message, "reply": message, "status": "rejected", "binding": {"state": "unresolved", "targets": []},
                "request_hash": request_hash, "created_at": time.time()})
            project["session_seq"] = seq
            return ("chat.rejected", message, None, None)
        self.repo.change(project_id, None, transaction=record)

    def _task(self, conn, project):
        if not (key := project.get("active_task_id")):
            return None
        row = self._query(conn, "SELECT payload FROM studio_agent_tasks WHERE project_id=? AND id=?",
                          project["id"], key).fetchone()
        if not row:
            raise ValueError("当前任务状态不存在")
        return TaskState.model_validate_json(row[0])

    def task(self, project_id):
        with self.repo.store.connection() as conn:
            return self._task(conn, self.repo._row(conn, project_id))

    def _write_task(self, conn, project, task):
        self._query(conn, """INSERT INTO studio_agent_tasks (project_id,id,revision,payload) VALUES (?,?,?,?)
            ON CONFLICT (project_id,id) DO UPDATE SET revision=excluded.revision,payload=excluded.payload""",
            project["id"], task.id, task.revision, task.model_dump_json())

    def configure_task(self, project_id, run_id, expected, command, first_goal):
        from studio_projects import ProjectConflict
        updated_task = None
        def change(conn, project):
            nonlocal updated_task
            run = project.get("run") or {}
            if (run.get("id") != run_id or run.get("status") != "running"
                    or (project["revision"], project.get("checks", {}), project["context_revision"]) != expected):
                raise ProjectConflict("项目已变化，请重新发送任务指令")
            current = self._task(conn, project)
            updated_task = apply_task_command(current, command, first_goal=first_goal)
            if current == updated_task:
                return None
            self._write_task(conn, project, updated_task)
            project["active_task_id"] = updated_task.id
            project["context_revision"] += 1
            run["task_id"] = updated_task.id
            if command and command.kind in {"new", "goal"}:
                project["last_query_run"] = None
                project["session_last_action"] = None
                run["shots"] = {}
                project["task_candidate_floor"] = project["event_seq"] + 1
            return ("task.updated", "当前任务状态已更新", None, None)
        return self.repo.change(project_id, None, transaction=change), updated_task

    def duration_issue(self, conn, project):
        task = self._task(conn, project)
        if not task or task.constraints.max_seconds is None:
            return None
        from mini_agent.video.edit_timeline import timeline_clips, timeline_length
        if timeline_length(timeline_clips(project["draft"], project["media_id"])) > task.constraints.max_seconds + 1e-6:
            return f"当前时间线超过任务的 {task.constraints.max_seconds:g} 秒总时长上限"
        return None

    def _memory(self, conn, project_id, item_id=None, *, all_states=False):
        sql = "SELECT payload FROM studio_project_memory WHERE project_id=?"
        args = [project_id]
        if item_id:
            sql += " AND id=?"
            args.append(item_id)
        if not all_states:
            sql += " AND state='active'"
        sql += " ORDER BY updated_at DESC,id"
        return [json.loads(row[0]) for row in self._query(conn, sql, *args).fetchall()]

    def memory(self, project_id, query="", *, limit=20, item_id=None, offset=0):
        with self.repo.store.connection() as conn:
            self.repo._row(conn, project_id)
            items = self._memory(conn, project_id, item_id)
        if query.strip():
            query = query.strip().casefold()
            tokens = terms(query)
            scored = []
            for row in items:
                text = (row["label"] + " " + row["value"]).casefold()
                score = (3 if query in text else 0) + len(tokens & terms(text)) / max(1, len(tokens))
                if score:
                    scored.append((score, row))
            items = [row for _, row in sorted(scored, key=lambda pair: -pair[0])]
        return items[offset:offset+limit]

    def _save_memory(self, conn, project, data, source_seq=None, *, item_id=None, forget=False):
        project_id = project["id"]
        old = self._memory(conn, project_id, item_id, all_states=True) if item_id else []
        if item_id and (not old or old[0]["state"] != "active"):
            raise KeyError("项目记忆不存在")
        previous = old[0] if old else {}
        if forget:
            item = {**previous, "state": "forgotten", "updated_at": time.time()}
        else:
            kind = data.get("kind", previous.get("kind", "decision"))
            if not isinstance(kind, str) or kind not in MEMORY_KINDS:
                raise ValueError("记忆类型无效")
            label = short_text(data.get("label", previous.get("label")), 40, "记忆名称")
            value = short_text(data.get("value", previous.get("value")), 500, "记忆内容")
            key = " ".join(label.casefold().split())
            if not item_id:
                row = self._query(conn, """SELECT payload FROM studio_project_memory
                    WHERE project_id=? AND memory_key=? AND state='active' ORDER BY updated_at DESC LIMIT 1""",
                    project_id, key).fetchone()
                previous = json.loads(row[0]) if row else {}
            item = {"id": previous.get("id") or uuid4().hex, "key": key, "kind": kind, "label": label,
                    "value": value, "state": "active", "updated_at": time.time(),
                    "source_seq": source_seq, "source": "conversation" if source_seq else "manual"}
        # Keep provenance of superseded chat values out of automatic context.
        if previous and previous.get("source_seq") and not forget and (
                previous["value"] != item["value"] or previous.get("source_seq") != source_seq):
            self._write_memory(conn, project_id, {**previous, "id": uuid4().hex, "state": "superseded"})
        self._write_memory(conn, project_id, item)
        project["context_revision"] += 1
        return item

    def _write_memory(self, conn, project_id, item):
        self._query(conn, """INSERT INTO studio_project_memory (project_id,id,memory_key,state,updated_at,payload)
            VALUES (?,?,?,?,?,?) ON CONFLICT(project_id,id) DO UPDATE SET
            memory_key=excluded.memory_key,state=excluded.state,updated_at=excluded.updated_at,payload=excluded.payload""",
            project_id, item["id"], item["key"], item["state"], item["updated_at"], encode(item))

    def manage_memory(self, project_id, body):
        op = body.get("op")
        item_id = body.get("id")
        if op not in ("save", "forget") or (item_id is not None and not isinstance(item_id, str)) or (op == "forget" and not item_id):
            raise ValueError("记忆操作无效")
        result = None
        def change(conn, project):
            nonlocal result
            result = self._save_memory(conn, project, body, item_id=item_id, forget=op == "forget")
            return ("memory.changed", "项目记忆已更新", None, None)
        self.repo.change(project_id, None, transaction=change)
        return result

    def _carry_task(self, conn, project, run, event, conversation):
        kind = event["type"]
        receipt_event = kind in {"tools.applied", "shot.ready", "candidates.ready", "sequence.reviewed", "plan.ready",
                                 "delivery.ready"}
        if not run.get("task_id") or run["task_id"] != project.get("active_task_id"):
            return
        if not receipt_event and "pending" not in conversation:
            return
        task = self._task(conn, project)
        if receipt_event:
            payload = event["payload"]
            receipt = {"seq": event["seq"], "type": kind, "revision": project["revision"],
                       "message": event["message"][:180]}
            for field in ("tools", "retrieval_id", "action"):
                if payload.get(field):
                    receipt[field] = payload[field]
            if event["shot_id"]:
                receipt["shot_id"] = event["shot_id"]
            fields = {"receipts": [*task.receipts[-11:], receipt], "pending": None}
            if "action" in payload:
                fields["last_action"] = payload["action"]
            self._write_task(conn, project, task.changed(**fields))
        elif task.pending != conversation["pending"]:
            self._write_task(conn, project, task.changed(pending=conversation["pending"]))

    def record_event(self, conn, project, event, conversation=None):
        run = project["run"] or {}
        key = run.get("turn_id")
        project_id = project["id"]
        kind = event["type"]
        conversation = conversation or {}
        if event.get("actor") != "manual":
            self._carry_task(conn, project, run, event, conversation)
        if kind == "user.verify_manual" and conversation.get("instruction"):
            data = event["payload"]
            item = {"id": data["turn_id"], "seq": event["seq"], "run_id": None, "task_id": project.get("active_task_id"),
                    "instruction": conversation["instruction"], "status": "manual", "created_at": event["at"],
                    "model_reply": None, "receipt": event["message"], "reply": event["message"],
                    "binding": {"state": "bound", "targets": event.get("archive_ids", [])},
                    "commits": [event["seq"]]}
            self._insert_turn(conn, project, item)
            project["session_seq"] = event["seq"]
            return
        if not key:
            return
        if kind == "run.started":
            turn = {"id": key, "seq": event["seq"], "run_id": run["id"], "task_id": run.get("task_id"),
                    "instruction": conversation.get("instruction", run["prompt"]), "model_reply": None,
                    "status": "running", "created_at": event["at"], "receipt": None, "reply": None,
                    "request_hash": run["turn_hash"], "binding": {"state": "unresolved", "targets": []}, "commits": []}
            self._insert_turn(conn, project, turn)
            project["session_seq"] = event["seq"]
            return
        if event.get("actor") == "manual" or (kind not in TERMINAL_EVENTS | {"task.updated", "target.resolved"}
                and not event.get("actor") and "action" not in event["payload"]):
            return
        row = self._query(conn, """SELECT payload FROM studio_chat_turns WHERE project_id=? AND request_id=?""",
                          project_id, key).fetchone()
        if not row:
            return
        turn = json.loads(row[0])
        if kind == "task.updated":
            turn["task_id"] = run.get("task_id")
        elif kind == "target.resolved":
            turn["binding"] = conversation["binding"]
        elif kind in {"tools.applied", "shot.ready"} and "action" in event["payload"]:
            turn["last_action"] = event["payload"]["action"]
            project["session_last_action"] = turn["last_action"]
        elif kind in TERMINAL_EVENTS and turn["status"] == "running":
            model_reply = conversation.get("model_reply")
            receipt = None if model_reply and conversation.get("plain_answer") else event["message"]
            turn.update(status=run["status"], reply=model_reply if receipt is None else receipt,
                        receipt=receipt, model_reply=model_reply, suggestion=run.get("suggestion"),
                        attachments=run.get("attachments", []), execution_status=conversation.get("execution_status"))
            turn["wiki_eligible"] = kind == "tools.finished" and run.get("requires_cloud") is True and conversation.get("wiki_eligible", False)
            project["session_seq"] = event["seq"]
        if event.get("actor") == "agent" and kind != "task.updated":
            turn.setdefault("commits", []).append(event["seq"])
        self._query(conn, """UPDATE studio_chat_turns SET payload=? WHERE project_id=? AND request_id=?""",
                    encode(turn), project_id, key)

    def decision_source(self, project_id, turn_id, *, code=None, message_id=None, keywords=()):
        """Read one explicitly cited archived decision, preserving its original span."""
        locator = re.compile(rf"代号\s*{re.escape(code)}(?![\w-])", re.I) if code else None
        matches = []
        with self.repo.store.connection() as conn:
            self.repo._row(conn, project_id)
            current = self._by_request(conn, project_id, turn_id) if turn_id else None
            cursor = current["seq"] if current else 2**53
            excluded, old_values = self._suppressed(conn, project_id)
            while rows := self._turns(conn, project_id, cursor, 100):
                for turn in rows:
                    for role in ("user", "assistant"):
                        ref = f"{turn['seq']}:{role}"
                        if message_id and ref != message_id:
                            continue
                        value = self._message_text(turn, role, excluded, old_values)
                        if not value or locator and not locator.search(value) or any(k.casefold() not in value.casefold() for k in keywords):
                            continue
                        lines = list(re.finditer(r"(?:剪辑)?(?:决议|决定)\s*[：:][^\r\n]{1,300}", value))
                        if message_id and not lines and len(value) <= 300:
                            matches.append({"message_id": ref, "offset": 0, "quote": value})
                        else:
                            matches.extend({"message_id": ref, "offset": line.start(), "quote": line[0]} for line in lines)
                        if len(matches) > 1:
                            return None
                cursor = rows[-1]["seq"]
        return matches[0] if matches else None

    def context(self, project_id, instruction, current_request):
        with self.repo.store.connection() as conn:
            current = self._query(conn, """SELECT seq FROM studio_chat_turns WHERE project_id=? AND request_id=?""",
                                  project_id, current_request).fetchone()
            cutoff = current[0] if current else 2**53
            recent = self._turns(conn, project_id, cutoff, RECENT_TURNS)
            excluded, old_values = self._suppressed(conn, project_id)
            project = self.repo._row(conn, project_id)
            last = project.get("session_last_action")
        recent = [row for row in recent if row.get("task_id") == project.get("active_task_id")
                  and row["seq"] >= (project.get("task_candidate_floor") or 0)]
        history = self._summaries(recent, excluded, old_values, 500, 300)
        return {"recent": history, "last_action": last}

    def _suppressed(self, conn, project_id):
        memories = self._memory(conn, project_id, all_states=True)
        obsolete = [m for m in memories if m["state"] == "forgotten"]
        active = {m["value"] for m in memories if m["state"] == "active"}
        return {m.get("source_seq") for m in obsolete}, {
            m["value"] for m in obsolete if len(m["value"]) >= 4 and m["value"] not in active}

    @staticmethod
    def _summaries(rows, excluded, old_values, user_limit, reply_limit):
        def hide(text, limit):
            for value in old_values:
                text = text.replace(value, "[已遗忘]")
            return text[:limit]
        return [{"seq": row["seq"], "user": hide(row["instruction"], user_limit),
                 "reply": hide(row.get("receipt") or row.get("reply") or row.get("model_reply") or "", reply_limit)}
                for row in reversed(rows) if row["seq"] not in excluded and row["status"] != "running"]

    def model_history(self, project_id, before):
        with self.repo.store.connection() as conn:
            rows = self._turns(conn, project_id, before or 2**53, 7)
            excluded, old_values = self._suppressed(conn, project_id)
        return {"turns": self._summaries(rows[:6], excluded, old_values, 350, 250),
                "next_before": rows[5]["seq"] if len(rows) > 6 else None}

    @staticmethod
    def _message_text(turn, role, excluded, old_values):
        if turn["seq"] in excluded:
            return None
        value = turn["instruction"] if role == "user" else turn.get("model_reply")
        if value is not None and not any(old in value for old in old_values):
            return value
        return None

    def search_chat(self, project_id, keywords, *, role=None, before=None, limit=6):
        if not 1 <= len(keywords) <= 5 or not 2 <= limit <= 6 or role not in (None, "user", "assistant"):
            raise ValueError("对话检索参数无效")
        patterns = [re.compile(re.escape(short_text(word, 80, "关键词")), re.I) for word in keywords]
        hits = []
        cursor = before or 2**53
        with self.repo.store.connection() as conn:
            self.repo._row(conn, project_id)
            excluded, old_values = self._suppressed(conn, project_id)
            while True:
                rows = self._turns(conn, project_id, cursor, 100)
                if not rows:
                    break
                for turn in rows:
                    matches_in_turn = []
                    for side in (role,) if role else ("user", "assistant"):
                        original = self._message_text(turn, side, excluded, old_values)
                        if original is None:
                            continue
                        matches = [pattern.search(original) for pattern in patterns]
                        if not all(matches):
                            continue
                        offset = max(0, matches[0].start() - 40)
                        matches_in_turn.append({"message_id": f"{turn['seq']}:{side}", "role": side,
                            "excerpt": original[offset:offset+220], "offset": offset, "length": len(original)})
                    if hits and len(hits) + len(matches_in_turn) > limit:
                        return {"hits": hits, "next_before": previous_seq}
                    hits.extend(matches_in_turn)
                    previous_seq = turn["seq"]
                    if len(hits) >= limit:
                        return {"hits": hits, "next_before": previous_seq}
                cursor = rows[-1]["seq"]
        return {"hits": hits, "next_before": None}

    def read_message(self, project_id, message_id, offset=0):
        if not (match := re.fullmatch(r"([1-9]\d{0,15}):(user|assistant)", message_id)) or not 0 <= offset <= 2**31:
            raise ValueError("对话引用无效")
        seq, role = int(match[1]), match[2]
        with self.repo.store.connection() as conn:
            row = self._query(conn, "SELECT payload FROM studio_chat_turns WHERE project_id=? AND seq=?",
                              project_id, seq).fetchone()
            excluded, old_values = self._suppressed(conn, project_id)
        text = self._message_text(json.loads(row[0]), role, excluded, old_values) if row else None
        if text is None:
            raise KeyError("当前项目没有这条可读取的对话")
        return {"message_id": message_id, "role": role, "text": text[offset:offset+1200], "length": len(text),
                "next_offset": offset+1200 if offset+1200 < len(text) else None}


def bounded_context(messages, specs, budget=CONTEXT_BYTES):
    """Keep tool call and result groups intact. Never truncate the current instruction."""
    def size(current, tools):
        return len(encode({"messages": current, "tools": tools}).encode("utf-8"))
    if size(messages, specs) <= budget:
        return messages
    system, user, *rest = messages
    document = json.loads(user["content"])
    session = document.get("session", {})
    def envelope():
        return [system, {**user, "content": encode(document)}]
    result = envelope()
    # The full draft can be read through a tool; recent conversation is much harder to reconstruct.
    last_group = max((i for i, msg in enumerate(rest) if msg["role"] == "assistant"), default=len(rest))
    reserve = min(budget // 4, size(rest[last_group:], [])) if rest else 0
    if size(result, specs) + reserve > budget:
        draft = document["initial"]
        document["initial"] = {"shot_count": len(draft["shots"]),
                               "clip_count": len((draft.get("sequence") or {}).get("clips", [])),
                               "use_read_timeline": True}
        result = envelope()
    for key in ("memory", "recent"):
        while session.get(key) and size(result, specs) + reserve > budget:
            session[key].pop(0 if key == "recent" else -1)
            if key == "recent":
                session["older_turns_omitted"] = True
            result = envelope()
    if size(result, specs) > budget:
        raise ValueError("本次指令与可用工具超出上下文预算，请缩小操作范围")
    # Prefer the newest complete tool exchange; shorten outputs to a receipt if necessary.
    grouped = []
    for message in rest:
        if message["role"] == "assistant":
            grouped.append([message])
        elif grouped:
            grouped[-1].append(message)
    for group in reversed(grouped):
        if size(result[:2] + group + result[2:], specs) > budget:
            reduced = [group[0], *[{**msg, "content": encode(compact_tool_result(json.loads(msg["content"])))}
                                   for msg in group[1:]]]
            if size(result[:2] + reduced + result[2:], specs) > budget:
                if not result[2:]:
                    raise ValueError("最新工具交互超出上下文预算；已提交的操作保留，请分步继续")
                break
            group = reduced
        result[2:2] = group
    return result
