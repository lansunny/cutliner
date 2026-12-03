import { useEffect, useState } from 'react';
import { ChevronDown, ScanLine, SlidersHorizontal, Square } from 'lucide-react';
import { readStudioJson } from './studio-response';

type Face = { id: string; avatar: string; visible_seconds: number; share: number; ranges: [number, number][] };
type Job = { id: string; status: string; stage?: string; error?: string };
type PeopleResponse = { index: { duration: number; people: Face[] } | null; job: Job | null };
const DEFAULT_PERSON_SHARE_PERCENT = 3;
const FALLBACK_PERSON_LIMIT = 5;
const MIN_DISPLAY_RANGE_SECONDS = 3;
const isActive = (job?: Job | null) => job?.status === 'running' || job?.status === 'cancelling';
const time = (seconds: number) => {
  const minutes = Math.floor(seconds / 60);
  return `${minutes}:${(seconds % 60).toFixed(1).padStart(4, '0')}`;
};

export default function PeoplePanel({ mediaId, token, preview, locate }: {
  mediaId: string; token: string; preview: (start: number, end: number) => void; locate: (start: number) => void;
}) {
  const path = `/api/media/${encodeURIComponent(mediaId)}/people`;
  const [data, setData] = useState<PeopleResponse>();
  const [threshold, setThreshold] = useState(DEFAULT_PERSON_SHARE_PERCENT);
  const [personId, setPersonId] = useState('');
  const [shown, setShown] = useState(30);
  const [error, setError] = useState('');
  const [pending, setPending] = useState(false);
  const [refresh, setRefresh] = useState(0);
  const active = isActive(data?.job);
  useEffect(() => {
    if (!token) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const read = async () => {
      try {
        const response = await fetch(path, { headers: { 'X-Studio-Token': token },
          signal: AbortSignal.any([controller.signal, AbortSignal.timeout(15000)]) });
        const next = await readStudioJson<PeopleResponse>(response);
        if (controller.signal.aborted) return;
        setData(next);
        if (isActive(next.job)) timer = setTimeout(() => void read(), 1500);
      } catch (e) {
        if (!controller.signal.aborted) setError(e instanceof Error ? e.message : '无法读取人物索引');
      }
    };
    void read();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [path, token, refresh]);

  async function command(url: string) {
    setPending(true);
    setError('');
    try {
      const response = await fetch(url, { method: 'POST', headers: {
        'Content-Type': 'application/json', 'X-Studio-Token': token,
      }, body: '{}', signal: AbortSignal.timeout(15000) });
      const job = await readStudioJson<Job>(response);
      setData(old => ({ index: old?.index ?? null, job }));
      if (url === path) { setPersonId(''); setShown(30); }
    } catch (e) {
      setError(e instanceof Error ? e.message : '人物分析请求未完成');
    } finally {
      setPending(false);
      setRefresh(i => i + 1);
    }
  }

  const indexedPeople = data?.index?.people ?? [];
  const isDefaultThreshold = threshold === DEFAULT_PERSON_SHARE_PERCENT;
  const matchingPeople = indexedPeople.filter(person => isDefaultThreshold
    ? person.share > DEFAULT_PERSON_SHARE_PERCENT / 100
    : person.share * 100 + 1e-8 >= threshold);
  const showFallback = isDefaultThreshold && matchingPeople.length === 0 && indexedPeople.length > 0;
  const people = showFallback ? indexedPeople.slice(0, FALLBACK_PERSON_LIMIT) : matchingPeople;
  const selected = people.find(person => person.id === personId);
  const visibleRanges = selected?.ranges.filter(([start, end]) => end >= start + MIN_DISPLAY_RANGE_SECONDS) ?? [];
  return <section className="people-panel" aria-label="整片人物索引">
    <div className="people-controls">
      <button className="people-action" type="button" disabled={!token || pending || active} onClick={() => void command(path)}>
        <ScanLine size={14}/>{data?.index ? '重新分析' : '分析整部影片'}
      </button>
      {active && data?.job && <button className="people-action" type="button" disabled={pending || data.job.status === 'cancelling'}
        onClick={() => void command(`/api/jobs/${data.job?.id}/cancel`)}><Square size={12}/>停止</button>}
      {error && <button className="people-action" type="button" onClick={() => { setError(''); setRefresh(i => i + 1); }}>刷新状态</button>}
    </div>
    {(active || data?.job?.status === 'interrupted' || data?.job?.status === 'cancelled') &&
      <p role="status">{data?.job?.stage || '正在分析'}</p>}
    {(error || data?.job?.status === 'failed') && <p role="alert">{error || data?.job?.error || '人物分析未完成'}</p>}
    {data?.index && <>
      <p className="people-summary">{showFallback ? `按露脸占比显示前 ${people.length} 位人物` :
        people.length ? `${people.length} 人达到阈值` : '没有检测到达到阈值的人物'}</p>
      <details className="people-filters">
        <summary><SlidersHorizontal size={14}/>高级筛选<ChevronDown size={14}/></summary>
        <label className="people-controls">最少露脸占全片
          <input type="range" min={0} max={100} step={.5} value={threshold} onChange={e => {
            setThreshold(Number(e.target.value)); setShown(30);
          }}/><output>{threshold}%</output>
        </label>
      </details>
      <div className="people-grid">
        {people.map(person => <button type="button" key={person.id} aria-pressed={selected?.id === person.id}
          onClick={() => { setPersonId(person.id); setShown(30); }}>
          {person.avatar ? <img src={`data:image/jpeg;base64,${person.avatar}`} alt="" loading="lazy"/> : <span className="people-avatar-placeholder" aria-hidden="true"/>}
          <span>人物 {person.id}<small>{(person.share * 100).toFixed(1)}% · {time(person.visible_seconds)}</small></span>
        </button>)}
      </div>
      {selected && <section aria-label={`人物 ${selected.id} 的露脸片段`}>
        <h3>人物 {selected.id} · {visibleRanges.length} 个露脸片段</h3>
        {visibleRanges.length === 0 ? <p>没有达到 {MIN_DISPLAY_RANGE_SECONDS} 秒的露脸片段</p> :
          <ol className="people-ranges">{visibleRanges.slice(0, shown).map(([start, end]) =>
            <li key={`${start}-${end}`}><button type="button" onClick={() => preview(start, end)}>
              {time(start)} 至 {time(end)}{end - start > 30 ? '（预览前 30 秒）' : ''}
            </button> <button type="button" onClick={() => locate(start)}>定位原片</button></li>)}</ol>}
        {visibleRanges.length > shown && <button type="button" onClick={() => setShown(n => n + 30)}>显示更多片段</button>}
      </section>}
    </>}
  </section>;
}
