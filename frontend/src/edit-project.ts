import { useCallback, useEffect, useRef, useState } from 'react';
import type { EditTransport } from './ag-ui-stream';
import type { Media, StoryboardShot } from './studio-types';
import type { EditTimeline } from './video-timeline-state';
import { connectionFailure, readStudioJson } from './studio-response';

export type EditDraft = { prompt: string; max_seconds: number | null; shots: StoryboardShot[]; sequence?: EditTimeline | null };
export type EditProject = {
  id: string; media_id: string; revision: number; event_seq: number;
  name: string; goal: string; context_revision: number;
  last_query_run?: string | null; session_seq?: number;
  draft: EditDraft; issues: string[];
  checks: Record<string, 'pending' | 'manual' | 'agent'>;
  run: null | { id: string; status: string; message: string; requires_cloud: boolean; mode: string };
  work: Record<string, { retrieval_id: string | null; message: string; status: string }>;
  delivery: null | { media: Media; revision: number; review_status: string };
};
export type ProjectSummary = Pick<EditProject, 'id' | 'media_id' | 'name' | 'goal'> & { is_default: boolean; updated_at?: number | null };
export type EditBinding = {
  state: 'unresolved' | 'project' | 'bound' | 'ambiguous';
  targets: string[];
  revision?: number;
};
export type EditExecution = 'committed' | 'pending' | 'no_edit' | 'answer';
export type SessionTurn = { id: string; seq: number; instruction: string; run_id: string | null; reply?: string;
  model_reply?: string | null; receipt?: string | null; task_id?: string | null;
  binding?: EditBinding; execution_status?: EditExecution;
  status: string; suggestion?: { goal: string }; attachments?: { label: string; url: string; filename: string }[] };
export type SessionPage = { session_id: string; turns: SessionTurn[]; next_before: number | null };
export type ProjectMemory = { id: string; label: string; value: string; kind: 'decision' | 'constraint' | 'preference' };
export type ProjectEvent = {
  seq: number; project_id: string; shot_id: string | null; run_id: string | null; message: string; type: string; revision: number;
  archive_ids?: string[];
  payload?: { tools?: string[]; view?: WorkspaceView; step?: string; retrieval_id?: string } & Partial<EditBinding>;
};
export type WorkspaceView = {
  monitor?: 'source' | 'sequence' | 'delivery' | 'fine_tune'; shot_id?: string; clip_ids?: string[];
  position?: number; playing?: boolean; muted?: boolean; fit?: boolean; panel?: 'media' | 'history' | 'archive' | 'candidates' | 'chat' | 'records';
  candidates_open?: boolean; reviewed_only?: boolean; timeline_zoom?: number; board_zoom?: number;
  arrange_board?: boolean; board_nodes?: { shot_id: string; x: number; y: number }[];
  glass?: boolean; background_paused?: boolean; palette?: number;
  open_media_id?: string; history_run_id?: string; candidate_run_id?: string; candidate_id?: string;
};
type Change = (draft: EditDraft) => EditDraft;

export function sameShotEvidence(before: StoryboardShot | undefined, after: StoryboardShot) {
  const goal = (shot: StoryboardShot) => shot.target.trim() || shot.title.trim() || shot.visual_query_en.trim();
  const a = before?.pick, b = after.pick;
  return !!before && goal(before) === goal(after) && before.route === after.route
    && before.visual_query_en === after.visual_query_en && before.target_seconds === after.target_seconds
    && a?.run_id === b?.run_id && a?.candidate_id === b?.candidate_id && a?.start === b?.start && a?.end === b?.end;
}

export function useEditProjects(token: string | undefined, mediaId: string, watch: boolean, streaming: boolean, report: (error: string) => void) {
  const data = useRef(new Map<string, EditProject>());
  const openedAt = useRef(new Map<string, number>());
  const pending = useRef(new Map<string, Change[]>());
  const tails = useRef(new Map<string, Promise<unknown>>());
  const opening = useRef(new Map<string, Promise<EditProject>>());
  const selection = useRef(new Map<string, string>());
  const [, setVersion] = useState(0);
  const [events, setEvents] = useState<{ project: string; items: ProjectEvent[] }>({ project: '', items: [] });
  const [transport, setTransport] = useState<{ project: string; mode: EditTransport }>();
  const tokenRef = useRef(token);
  tokenRef.current = token;
  const refresh = () => setVersion(value => value + 1);

  const request = useCallback(async <T,>(url: string, body?: unknown): Promise<T> => {
    let res: Response;
    try {
      res = await fetch(url, { method: body === undefined ? 'GET' : 'POST',
        headers: { 'X-Studio-Token': tokenRef.current || '', 'Content-Type': 'application/json' },
        ...(body === undefined ? {} : { body: JSON.stringify(body) }), signal: AbortSignal.timeout(7000) });
    } catch (error) {
      throw new Error(connectionFailure(error, body !== undefined));
    }
    return readStudioJson<T>(res);
  }, []);

  function ingest(p: EditProject) {
    if (!openedAt.current.has(p.id)) openedAt.current.set(p.id, p.event_seq);
    const previous = data.current.get(p.id);
    if (!previous || p.event_seq > previous.event_seq ||
        (p.event_seq === previous.event_seq && p.delivery?.media.id !== previous.delivery?.media.id)) {
      data.current.set(p.id, p); refresh();
    }
    return data.current.get(p.id)!;
  }

  function select(project: EditProject) {
    selection.current.set(project.media_id, project.id);
    try { localStorage.setItem(`cutliner.project.${project.media_id}`, project.id); } catch { /* Workspace remains usable. */ }
    const current = ingest(project);
    refresh();
    return current;
  }

  function switchTo(media: string, id: string, accept: (value: EditProject) => boolean = () => true) {
    return request<EditProject>(`/api/edit-projects/${id}`).then(value => {
      if (media && value.media_id !== media) throw new Error('项目不属于当前素材');
      return accept(value) ? select(value) : value;
    });
  }

  function create(media: string, name: string, goal: string) {
    return request<EditProject>('/api/edit-projects', {
      create: true, media_id: media, name, goal, request_id: crypto.randomUUID(),
    }).then(select);
  }

  function open(id: string, legacy: EditDraft) {
    const cached = data.current.get(selection.current.get(id) || '');
    if (cached) return Promise.resolve(cached);
    const inflight = opening.current.get(id);
    if (inflight) return inflight;
    let restored: string | null = null;
    try { restored = localStorage.getItem(`cutliner.project.${id}`); } catch { /* Optional preference. */ }
    const loadDefault = () => request<EditProject>('/api/edit-projects', { media_id: id, legacy_draft: legacy }).then(select);
    const work = (restored && /^[a-f0-9]{32}$/.test(restored) ? switchTo(id, restored).catch(loadDefault) : loadDefault())
      .finally(() => opening.current.delete(id));
    opening.current.set(id, work);
    return work;
  }

  function edit(media: string, change: Change, details?: { split: { parent: string; child: string } }) {
    const id = selection.current.get(media);
    if (!id) return;
    const list = pending.current.get(id) ?? [];
    list.push(change); pending.current.set(id, list); refresh();
    const previous = tails.current.get(id) || Promise.resolve();
    const work = previous.catch(() => {}).then(async () => {
      const p = data.current.get(id);
      try {
        if (!p) return;
        const draft = change(p.draft);
        if (draft === p.draft) return;
        ingest(await request<EditProject>(`/api/edit-projects/${p.id}/commands`, {
          op: 'set_draft', draft, expected_revision: p.revision, request_id: crypto.randomUUID(), ...details,
        }));
      } catch (error) {
        report((error as Error).message);
        try { if (p) ingest(await request<EditProject>(`/api/edit-projects/${p.id}`)); } catch { /* The subscription will reconnect. */ }
      } finally {
        list.shift(); refresh();
      }
    });
    tails.current.set(id, work);
  }

  async function action(media: string, route: string, fields: Record<string, unknown>, approvedRevision?: number) {
    const id = selection.current.get(media);
    if (!id) throw new Error('剪辑项目正在加载');
    await tails.current.get(id);
    const p = data.current.get(id);
    if (!p) throw new Error('剪辑项目正在加载');
    const url = `/api/edit-projects/${p.id}`;
    try {
      const value = await request<EditProject | { project: EditProject }>(`${url}/${route}`,
        { ...fields, expected_revision: approvedRevision ?? p.revision, request_id: crypto.randomUUID() });
      return ingest('project' in value ? value.project : value);
    } catch (error) {
      if ((error as { status?: number }).status === 409) {
        try { ingest(await request<EditProject>(url)); } catch { /* The subscription will reconnect. */ }
      }
      throw error;
    }
  }

  const projectId = selection.current.get(mediaId) || '';
  const project = data.current.get(projectId);
  const draft = project && (pending.current.get(projectId) ?? []).reduce((d, change) => change(d), project.draft);
  const view = events.project === project?.id ? events.items : [];

  useEffect(() => {
    if (!watch || !project?.id || !token) return;
    const id = project.id;
    const streamToken = token;
    const subscription = new AbortController();
    let cursor = Math.max(0, project.event_seq - 120);
    let busy = false;
    let retryAt = 0, failures = 0;
    setEvents({ project: id, items: [] });
    updateTransport(streaming ? 'connecting' : 'polling');

    function updateTransport(mode: EditTransport) {
      setTransport(old => old?.project === id && old.mode === mode ? old : { project: id, mode });
    }
    function append(items: ProjectEvent[]) {
      const fresh = items.filter(event => event.project_id === id && event.seq > cursor);
      if (!fresh.length) return;
      cursor = fresh[fresh.length - 1].seq;
      setEvents(old => ({ project: id, items: [...(old.project === id ? old.items : []), ...fresh].slice(-120) }));
    }
    async function tick() {
      if (busy || subscription.signal.aborted) return;
      busy = true;
      try {
        if (streaming && Date.now() >= retryAt) {
          try {
            const { readProjectStream } = await import('./ag-ui-stream');
            if (subscription.signal.aborted) return;
            await readProjectStream(id, mediaId, streamToken, cursor, subscription.signal, {
              onEvent: event => { if (!subscription.signal.aborted) append([event]); },
              onState: result => {
                if (subscription.signal.aborted) return;
                failures = 0;
                ingest(result);
                updateTransport('live');
              },
            });
          } catch { /* Catch up with JSON while reconnecting to the same cursor. */ }
          if (subscription.signal.aborted) return;
          retryAt = Date.now() + Math.min(15_000, 1000 * 2 ** Math.min(failures++, 4));
          updateTransport('polling');
        }

        const result = await request<EditProject>(`/api/edit-projects/${id}`);
        if (subscription.signal.aborted) return;
        ingest(result);
        if (result.event_seq > cursor) {
          const page = await request<{ events: ProjectEvent[] }>(
            `/api/edit-projects/${id}/events?after=${cursor}&limit=120`);
          if (!subscription.signal.aborted) append(page.events);
        }
      } catch { /* Existing project remains editable; the next poll retries. */ }
      finally { busy = false; }
    }
    void tick();
    const timer = setInterval(tick, 950);
    return () => { subscription.abort(); clearInterval(timer); };
    // Scope the cursor to the selected project; revisions advance within the stream.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [watch, project?.id, mediaId, token, streaming]);

  return { project, draft, open, edit, action, events: view, openedAt: project ? openedAt.current.get(project.id) : undefined,
    transport: transport?.project === project?.id ? transport?.mode : undefined,
    saving: Boolean(pending.current.get(projectId)?.length), request, create, switchTo };
}

export function useProjectConversation(token: string | undefined, project: EditProject | undefined, report: (error: string) => void) {
  const id = project?.id;
  const [page, setPage] = useState<SessionPage>();
  const fetchPage = async (projectId: string, signal?: AbortSignal, before?: number) => {
    const path = `/api/edit-projects/${projectId}/session${before ? `?before=${before}` : ''}`;
    return readStudioJson<SessionPage>(await fetch(path, { headers: { 'X-Studio-Token': token || '' }, signal }));
  };
  useEffect(() => {
    if (!id || !token) return;
    const abort = new AbortController();
    void fetchPage(id, abort.signal).then(fresh => {
      if (abort.signal.aborted || fresh.session_id !== id) return;
      setPage(old => old?.session_id === id && old.turns[0]?.seq < fresh.turns[0]?.seq
        ? { ...fresh, turns: [...old.turns.filter(t => t.seq < fresh.turns[0].seq), ...fresh.turns], next_before: old.next_before }
        : fresh);
    }).catch(e => { if (!abort.signal.aborted) report((e as Error).message); });
    return () => abort.abort();
    // Fetch at turn boundaries, not on every progress event.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [token, id, project?.session_seq]);
  const current = page?.session_id === id ? page : undefined;
  async function loadOlder() {
    if (!id || !current?.next_before) return;
    try {
      const older = await fetchPage(id, undefined, current.next_before);
      setPage(old => old?.session_id === id && old.next_before === current.next_before
        ? { ...older, turns: [...older.turns, ...old.turns] } : old);
    } catch (e) { report((e as Error).message); }
  }
  return { turns: current?.turns ?? [], loadOlder: current?.next_before ? loadOlder : undefined };
}
