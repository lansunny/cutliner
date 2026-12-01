import { useEffect, useRef, useState } from 'react';
import type { EditTransport } from './ag-ui-stream';
import type { Media, StoryboardShot } from './studio-types';
import type { EditTimeline } from './video-timeline-state';

export type EditDraft = { prompt: string; max_seconds: number | null; shots: StoryboardShot[]; sequence?: EditTimeline | null };
export type EditProject = {
  id: string; media_id: string; revision: number; event_seq: number;
  draft: EditDraft; issues: string[];
  checks: Record<string, 'pending' | 'manual' | 'agent'>;
  run: null | { id: string; status: string; message: string; requires_cloud: boolean; mode: string };
  work: Record<string, { retrieval_id: string | null; message: string; status: string }>;
  delivery: null | { media: Media; revision: number; review_status: string };
};
export type ProjectEvent = {
  seq: number; project_id: string; shot_id: string | null; run_id: string | null; message: string; type: string; revision: number;
  payload?: { tools?: string[]; view?: WorkspaceView; step?: string };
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
  const [, setVersion] = useState(0);
  const [events, setEvents] = useState<{ project: string; items: ProjectEvent[] }>({ project: '', items: [] });
  const [transport, setTransport] = useState<{ project: string; mode: EditTransport }>();
  const tokenRef = useRef(token);
  tokenRef.current = token;
  const refresh = () => setVersion(value => value + 1);

  async function request<T>(url: string, body?: unknown): Promise<T> {
    const res = await fetch(url, { method: body === undefined ? 'GET' : 'POST',
      headers: { 'X-Studio-Token': tokenRef.current || '', 'Content-Type': 'application/json' },
      ...(body === undefined ? {} : { body: JSON.stringify(body) }), signal: AbortSignal.timeout(7000) });
    const value = await res.json();
    if (!res.ok) throw Object.assign(new Error(value.error || '剪辑服务暂不可用'), { status: res.status });
    return value;
  }

  function ingest(p: EditProject) {
    if (!openedAt.current.has(p.id)) openedAt.current.set(p.id, p.event_seq);
    const previous = data.current.get(p.media_id);
    if (!previous || p.id !== previous.id || p.event_seq > previous.event_seq ||
        (p.event_seq === previous.event_seq && p.delivery?.media.id !== previous.delivery?.media.id)) {
      data.current.set(p.media_id, p); refresh();
    }
    return data.current.get(p.media_id)!;
  }

  function open(id: string, legacy: EditDraft) {
    const cached = data.current.get(id);
    if (cached) return Promise.resolve(cached);
    const inflight = opening.current.get(id);
    if (inflight) return inflight;
    const work = request<EditProject>('/api/edit-projects', { media_id: id, legacy_draft: legacy })
      .then(ingest).finally(() => opening.current.delete(id));
    opening.current.set(id, work);
    return work;
  }

  function edit(id: string, change: Change) {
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
          op: 'set_draft', draft, expected_revision: p.revision, request_id: crypto.randomUUID(),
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

  async function action(id: string, route: string, fields: Record<string, unknown>, approvedRevision?: number) {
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

  const project = data.current.get(mediaId);
  const draft = project && (pending.current.get(mediaId) ?? []).reduce((d, change) => change(d), project.draft);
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
    saving: Boolean(pending.current.get(mediaId)?.length) };
}
