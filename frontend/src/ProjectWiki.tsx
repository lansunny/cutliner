import { useEffect, useState } from 'react';
import { ArrowLeft, RefreshCw } from 'lucide-react';

type Archive = { id: string; name: string; kind: 'shot' | 'clip'; archived: boolean; parent_id?: string };
type Index = { summary: string; decisions?: string[]; pending?: string[]; message_id: string; source_turn?: number };
type Home = { goal: string; task: string | null; pending: string | null; index: Index | null;
  archives: Archive[]; next_offset: number | null };
type Entry = { seq: number; type: string; tools: string[]; actor: 'manual' | 'agent';
  before_revision: number; revision: number; message_id: string | null };
type ClipValue = { name: string; source: { media_id: string; start?: number; end?: number };
  placement: { track: number; at: number } | null; review: { status: string } };
type Change = { before: ClipValue | null; after: ClipValue | null; parent_id: string | null };
type Request = <T>(url: string, body?: unknown) => Promise<T>;
type ClipPage = { archive: Archive; index: Index | null };
const PAGE = 8;
const eventLabel: Record<string, string> = {
  'tools.applied': '剪辑修改', 'user.set_draft': '手动剪辑', 'user.verify_manual': '人工核对',
  'user.restore_revision': '恢复版本', 'shot.ready': '更新选片', 'shot.needs_input': '待确认',
  'candidates.ready': '找到候选', 'sequence.reviewed': '核对片段', 'plan.ready': '更新分镜',
  'project.created': '创建项目', 'delivery.ready': '交付成片',
};

function describe(value: ClipValue | null) {
  if (!value) return '无';
  const source = value.source.start === undefined ? '未选片' : `${value.source.start}–${value.source.end} 秒`;
  const placement = value.placement ? `V${value.placement.track} · ${value.placement.at.toFixed(2)} 秒` : '未上轨';
  const review = { pending: '待核对', agent: 'Agent 已核对', manual: '人工已核对', pass: '通过',
    reject: '未通过', rejected: '未通过', blocked: '复核受阻', uncertain: '证据不足' }[value.review.status] ?? value.review.status;
  return `${value.name} · ${source} · ${placement} · ${review}`;
}

export default function ProjectWiki({ base, request, initialArchives }: {
  base: string; request: Request; initialArchives?: string[];
}) {
  const [home, setHome] = useState<Home>();
  const [clip, setClip] = useState<ClipPage>();
  const [related, setRelated] = useState<Archive[]>();
  const [events, setEvents] = useState<Entry[]>([]);
  const [next, setNext] = useState<number | null>(null);
  const [changes, setChanges] = useState<Record<number, Change[]>>({});
  const [original, setOriginal] = useState<{ id: string; text: string; next: number | null }>();
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  function fail(reason: unknown) { setError((reason as Error).message); }
  async function loadHome() {
    setClip(undefined); setOriginal(undefined);
    setRelated(undefined);
    setHome(await request<Home>(`${base}/wiki`));
  }
  async function openClip(id: string) {
    setOriginal(undefined); setChanges({});
    const key = encodeURIComponent(id);
    const [page, history] = await Promise.all([
      request<ClipPage>(`${base}/wiki?archive=${key}`),
      request<{ events: Entry[]; next_before: number | null }>(`${base}/archives?archive=${key}`),
    ]);
    setClip(page); setEvents(history.events); setNext(history.next_before);
  }
  async function openOriginal(id: string, offset = 0) {
    const page = await request<{ text: string; next_offset: number | null }>(
      `${base}/message?id=${encodeURIComponent(id)}&offset=${offset}`);
    setOriginal(previous => ({ id, text: (offset && previous?.id === id ? previous.text : '') + page.text, next: page.next_offset }));
  }
  async function run(action: () => Promise<unknown>) {
    setBusy(true); setError('');
    try { await action(); } catch (reason) { fail(reason); } finally { setBusy(false); }
  }
  useEffect(() => {
    let active = true;
    const ids = [...new Set(initialArchives ?? [])];
    setBusy(true);
    const load = async () => {
      if (ids.length === 1) {
        const key = encodeURIComponent(ids[0]);
        const [page, history] = await Promise.all([
          request<ClipPage>(`${base}/wiki?archive=${key}`),
          request<{ events: Entry[]; next_before: number | null }>(`${base}/archives?archive=${key}`),
        ]);
        if (active) { setClip(page); setEvents(history.events); setNext(history.next_before); }
      } else if (ids.length) {
        const pages = await Promise.all(ids.slice(0, PAGE).map(id =>
          request<ClipPage>(`${base}/wiki?archive=${encodeURIComponent(id)}`)));
        if (active) setRelated(pages.map(page => page.archive));
      } else {
        const page = await request<Home>(`${base}/wiki`);
        if (active) setHome(page);
      }
    };
    void load().catch(reason => { if (active) fail(reason); })
      .finally(() => { if (active) setBusy(false); });
    return () => { active = false; };
  }, [base, request, initialArchives]);

  const clipId = clip?.archive.id;
  const atHome = Boolean(home && !clipId && !related);
  const indexVersion = clipId ? clip?.index?.source_turn : home?.index?.source_turn;
  useEffect(() => {
    if (!clipId && !atHome) return;
    let active = true, fetching = false;
    // Only watch the open page. Leave the loaded event list and its scroll position alone.
    const timer = window.setInterval(() => {
      if (document.hidden || fetching) return;
      fetching = true;
      const fetchIndex = clipId
        ? request<ClipPage>(`${base}/wiki?archive=${encodeURIComponent(clipId)}`).then(page => {
          if (active) setClip(old => old?.archive.id !== clipId || (page.index?.source_turn ?? 0) < (old.index?.source_turn ?? 0)
            ? old : page);
        })
        : request<Home>(`${base}/wiki`).then(page => {
          if (active) setHome(old => !old || (page.index?.source_turn ?? 0) < (old.index?.source_turn ?? 0)
            ? old : { ...old, goal: page.goal, task: page.task, pending: page.pending, index: page.index });
        });
      void fetchIndex.catch(() => { /* The manual refresh reports the error. */ }).finally(() => { fetching = false; });
    }, indexVersion ? 5000 : 3500);
    return () => { active = false; window.clearInterval(timer); };
  }, [base, request, clipId, atHome, indexVersion]);

  const index = clip ? clip.index : home?.index;
  const list = related ?? home?.archives;
  return <div className="project-wiki">
    {error && <p role="alert">{error}</p>}
    {busy && !clip && !list && <p role="status">读取中…</p>}
    <div className="wiki-nav">
      {(clip || related) && <button type="button" className="lg" disabled={busy} onClick={() => void run(loadHome)}>
        <ArrowLeft size={13}/>项目 Wiki</button>}
      {clip?.archive.parent_id && <button type="button" className="lg" disabled={busy}
        onClick={() => void run(() => openClip(clip.archive.parent_id!))}>查看拆分来源</button>}
      {(!related || clip) && <button type="button" className="lg wiki-refresh" aria-label="刷新项目 Wiki" title="刷新"
        disabled={busy} onClick={() => void run(() => clip ? openClip(clip.archive.id) : loadHome())}><RefreshCw size={14}/></button>}
    </div>
    {clip ? <>
      <p><strong>{clip.archive.name}</strong> · {clip.archive.kind === 'shot' ? '分镜' : '轨道片段'}{clip.archive.archived ? ' · 已归档' : ''}</p>
    </> : !related && <>
      {home?.goal && <p>项目目标 · {home.goal}</p>}
      {home?.task && <p>当前任务 · {home.task}</p>}
      {home?.pending && <p>待确认 · {home.pending}</p>}
    </>}
    {index && (clip || !related) && <>
      <p>{index.summary}</p>
      {!!index.decisions?.length && <><strong>关键决定</strong><ul>{index.decisions.map((text, i) => <li key={i}>{text}</li>)}</ul></>}
      {!!index.pending?.length && <><strong>待处理事项</strong><ul>{index.pending.map((text, i) => <li key={i}>{text}</li>)}</ul></>}
      <button type="button" className="lg" disabled={busy} onClick={() => void run(() => openOriginal(index.message_id))}>查看摘要来源</button>
    </>}
    {clip ? <div className="project-list">{events.map(event => <details key={event.seq} onToggle={toggle => {
      if (!toggle.currentTarget.open || changes[event.seq]) return;
      void run(async () => {
        const data = await request<{ changes: Change[] }>(`${base}/archive-diff?seq=${event.seq}&archive=${clip.archive.id}`);
        setChanges(previous => ({ ...previous, [event.seq]: data.changes }));
      });
    }}>
      <summary>{event.actor === 'manual' ? '人工' : 'Agent'} · {eventLabel[event.type] ?? '操作记录'} · v{event.before_revision} → v{event.revision}</summary>
      {changes[event.seq]?.map((change, i) => <div key={i}><p>变更前 · {describe(change.before)}</p><p>变更后 · {describe(change.after)}</p></div>)}
      {event.message_id && <button type="button" className="lg" disabled={busy}
        onClick={() => void run(() => openOriginal(event.message_id!))}>查看原话</button>}
    </details>)}
      {next !== null && <button type="button" className="lg" disabled={busy} onClick={() => void run(async () => {
        const page = await request<{ events: Entry[]; next_before: number | null }>(`${base}/archives?archive=${clip.archive.id}&before=${next}`);
        setEvents(old => [...old, ...page.events]); setNext(page.next_before);
      })}>更早的记录</button>}
    </div> : <div className="project-list">{list?.map(archive => <button type="button" className="project-row lg"
      disabled={busy} key={archive.id} onClick={() => void run(() => openClip(archive.id))}>
      <strong>{archive.name}</strong><small>{archive.kind === 'shot' ? '分镜' : '轨道片段'}{archive.archived ? ' · 已归档' : ''}</small>
    </button>)}
      {related && initialArchives && related.length < initialArchives.length && <button type="button" className="lg"
        disabled={busy} onClick={() => void run(async () => {
          const more = await Promise.all(initialArchives.slice(related.length, related.length + PAGE).map(id =>
            request<ClipPage>(`${base}/wiki?archive=${encodeURIComponent(id)}`)));
          setRelated([...related, ...more.map(page => page.archive)]);
        })}>更多关联片段</button>}
      {!related && home && home.next_offset !== null && <button type="button" className="lg" disabled={busy} onClick={() => void run(async () => {
        const page = await request<Home>(`${base}/wiki?offset=${home.next_offset}`);
        setHome({ ...page, archives: [...home.archives, ...page.archives] });
      })}>更多片段</button>}
    </div>}
    {original && <section aria-label="指令原文"><p style={{ whiteSpace: 'pre-wrap' }}>{original.text}</p>
      {original.next !== null && <button type="button" className="lg" disabled={busy}
        onClick={() => void run(() => openOriginal(original.id, original.next!))}>继续读原话</button>}
    </section>}
  </div>;
}
