import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import { flowPalettes } from './flowPalettes';
import { Archive, ArrowDownToLine, ArrowRight, ArrowUpRight, Captions, Check, ChevronDown, CircleHelp, Clapperboard, Ellipsis, Expand, Film, History, LibraryBig, LoaderCircle, MessageSquare, PanelLeftClose, PanelLeftOpen, Pause, Pencil, Play, Plus, RotateCcw, ScanLine, Search, Settings2, ShieldCheck, SkipBack, SkipForward, SlidersHorizontal, Square, Star, Trash2, Users, Volume2, VolumeX, WifiOff, Workflow, X } from 'lucide-react';
import AgentConsole from './AgentConsole';
import ContextMenu, { menuAnchor, opensMenu } from './AssetMenu';
import PeoplePanel from './PeoplePanel';
import type { MenuAnchor } from './AssetMenu';
import ArtifactVersions from './ArtifactVersions';
import StoryboardPanel, { GlassField, StoryboardActivity, StoryboardBoard } from './Storyboard';
import ProjectMenu from './ProjectMenu';
import CutRuler from './CutRuler';
import VideoTimeline from './VideoTimeline';
import SequenceMonitor from './SequenceMonitor';
import { sameShotEvidence, useEditProjects, useProjectConversation } from './edit-project';
import type { EditProject } from './edit-project';
import type { BoardDrop, ChatTurn, InstructionTarget } from './Storyboard';
import { blankShot, connectShots, MAX_ASSEMBLY_SECONDS, MAX_SHOTS, readStoryboardDrop, reorderShots, startStoryboardDrag, useStoryboards } from './storyboard-state';
import type { BoardPositions, DropTarget, StoryboardDrag } from './storyboard-state';
import type { Artifact, Bootstrap, Candidate, Delivery, Job, Media, Run, StoryboardShot } from './studio-types';
import { formatTimecode as timecode, restoreRange } from './editor-state';
import { clipAt, endAt, freezeTimeline, MAX_VIDEO_CLIPS, MIN_CLIP, nextTrack, previewPlaylist, sequenceDuration, timelineClips } from './video-timeline-state';
import type { EditTimeline, ShotTimelineEdit, SourceClip, TimelineSplit, VisibleClip } from './video-timeline-state';
import { connectionFailure, mediaFailure, readStudioJson } from './studio-response';
import { useWorkbenchDocks } from './use-workbench-docks';
import ProjectHome from './ProjectHome';
import { readStudioLocation, rememberProject, studioLocationKey, writeStudioLocation } from './studio-location';
import type { StudioLocation } from './studio-location';
declare global { interface Window { LiquidGlass?: { refresh: () => void; rebuild: () => void } } }

const routeNames: Record<string, string> = { visual: '视觉', audio_visual: '声画', hybrid: '联合', dialogue: '对白' };
const editProgressTypes = new Set(['run.started', 'step.started', 'plan.started', 'plan.ready', 'shot.started', 'shot.search',
  'shot.review', 'candidates.ready', 'shot.ready', 'shot.needs_input', 'tools.planning', 'tools.applied',
  'export.confirmed', 'render.progress', 'output.review']);
const artifactMedia = (artifact?: Artifact) => artifact?.media ? { ...artifact.media, filename: `cutliner_v${String(artifact.version).padStart(2, '0')}.mp4` } : null;
function historyLabel(run: Run) {
  if (run.review_status === 'manual_exported') return '手动导出';
  if (run.review_status === 'review_blocked') return '复核待确认';
  if (run.review_status === 'operation_failed') return '本次操作未完成';
  if (run.review_status === 'cancelled') return '已停止';
  if (run.review_status === 'interrupted') return '服务重启 · 已中断';
  if (run.review_status === 'no_match') return '当前范围未通过';
  return run.delivery?.reviewed ? 'Agent 已交付' : `${routeNames[run.route]} · ${run.candidates.length} 个候选`;
}
const LIBRARY_PAGE_SIZE = 40;
const libraryTabs = [['media', '素材库', LibraryBig], ['people', '人物', Users], ['history', '检索历史', History], ['archive', '已移除', Archive]] as const;
type LibraryTab = typeof libraryTabs[number][0];
const IconButton = ({ label, children, className = '', quiet = false, ...props }: { label: string; children: ReactNode; className?: string; quiet?: boolean } & React.ButtonHTMLAttributes<HTMLButtonElement>) => <button type="button" className={`icon-button ${quiet ? 'cl-control cl-icon' : 'lg'} ${className}`} aria-label={label} title={label} {...props}>{children}</button>;

export default function App() {
  const [route, setRoute] = useState(readStudioLocation);
  const routeRef = useRef(route);
  const [resolvedRoute, setResolvedRoute] = useState('');
  const [routeError, setRouteError] = useState('');
  const [routeAttempt, setRouteAttempt] = useState(0);
  const [visitedEditor, setVisitedEditor] = useState(route.view === 'editor' && !route.mediaId && !route.projectId);
  const [animateHello, setAnimateHello] = useState(route.view === 'home');
  const lastEditor = useRef<StudioLocation>({ view: 'editor' });
  const routeKey = studioLocationKey(route);
  const editorVisible = route.view === 'editor' && (!route.mediaId && !route.projectId || resolvedRoute === routeKey);
  const navigate = useCallback((target: StudioLocation, replace = false, resolved = false) => {
    if (target.view === 'editor') setAnimateHello(false);
    setRouteError(''); routeRef.current = target;
    setResolvedRoute(resolved ? studioLocationKey(target) : '');
    if (target.view === 'editor' && (resolved || !target.mediaId && !target.projectId)) setVisitedEditor(true);
    writeStudioLocation(target, replace);
    setRoute(target);
  }, []);
  useEffect(() => {
    const pop = () => {
      const next = readStudioLocation(); routeRef.current = next;
      setAnimateHello(false); setRouteError(''); setResolvedRoute(''); setRoute(next);
      if (next.view === 'editor' && !next.mediaId && !next.projectId) setVisitedEditor(true);
    };
    window.addEventListener('popstate', pop);
    return () => window.removeEventListener('popstate', pop);
  }, []);
  const [data, setData] = useState<Bootstrap | null>(null);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [activeId, setActiveId] = useState('');
  const [runId, setRunId] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [position, setPosition] = useState(0);
  const [rulerAnchor, setRulerAnchor] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [muted, setMuted] = useState(true);
  const [speed, setSpeed] = useState(1);
  const [job, setJob] = useState<Job | null>(null);
  const [connection, setConnection] = useState<'connecting' | 'connected' | 'reconnecting'>('connecting');
  const [stopping, setStopping] = useState(false);
  const [retryConsent, setRetryConsent] = useState(false);
  const [libraryTab, setLibraryTab] = useState<LibraryTab>('media');
  const docks = useWorkbenchDocks();
  const libraryRail = !docks.compact && docks.collapsed;
  const [candidatesOpen, setCandidatesOpen] = useState(true);
  const [storyboardShotId, setStoryboardShotId] = useState('');
  const [storyboardCandidatePreview, setStoryboardCandidatePreview] = useState<{ scope: string; candidateId: string; range: [number, number] } | null>(null);
  const [candidateBatchChoice, setCandidateBatchChoice] = useState<{ scope: string; id: string }>();
  const [unavailableBatch, setUnavailableBatch] = useState('');
  const [chatByMedia, setChatByMedia] = useState<Record<string, ChatTurn[]>>({});
  const [composerSeed, setComposerSeed] = useState<{ project: string; value: string }>();
  const [archiveJump, setArchiveJump] = useState<{ project: string; ids: string[] }>();
  const [recordsOpen, setRecordsOpen] = useState(false);
  const [libraryQuery, setLibraryQuery] = useState('');
  const [libraryPage, setLibraryPage] = useState(0);
  const [savingFavorite, setSavingFavorite] = useState<string | null>(null);
  const [assetMenu, setAssetMenu] = useState<{ id: string; x: number; y: number; anchor: HTMLElement }>();
  const [candidateMenu, setCandidateMenu] = useState<(MenuAnchor & { id: string; batch: string })>();
  const [renaming, setRenaming] = useState<{ item: Media; value: string }>();
  const [importPath, setImportPath] = useState('');
  const [importing, setImporting] = useState(false);
  const [singleOutput, setOutput] = useState<Media | null>(null);
  const [delivery, setDelivery] = useState<Delivery | null>(null);
  const [artifactId, setArtifactId] = useState('');
  const [loadingArtifact, setLoadingArtifact] = useState(false);
  const [historyPreview, setHistoryPreview] = useState(false);
  const [unsupportedMedia, setUnsupportedMedia] = useState('');
  const [still, setStill] = useState<{ id: string; at: number }>();
  const [previewRange, setPreviewRange] = useState<{ url: string; start: number; end: number; scope?: string } | null>(null);
  const [previewError, setPreviewError] = useState('');
  const [previewAttempt, setPreviewAttempt] = useState(0);
  const [onlyReviewed, setOnlyReviewed] = useState(false);
  const [fit, setFit] = useState(true);
  const [glass, setGlass] = useState(true);
  const [palette, setPalette] = useState(0);
  const [loadedDuration, setLoadedDuration] = useState<{ id: string; seconds: number }>();
  const [showSource, setShowSource] = useState(false);
  const [outputPosition, setOutputPosition] = useState(0);
  const [outputPlaying, setOutputPlaying] = useState(false);
  const [sequencePreview, setSequencePreview] = useState(false);
  const [sequencePlaying, setSequencePlaying] = useState(false);
  const [directPlaying, setDirectPlaying] = useState(false);
  const [sequenceCursor, setSequenceCursor] = useState(0);
  const [sequenceSelection, setSequenceSelection] = useState<string[]>([]);
  const [fineTuneId, setFineTuneId] = useState<string>();
  const [inspectedTime, setInspectedTime] = useState<number>();
  const [previewReady, setPreviewReady] = useState<Record<string, boolean>>({});
  const [timelineView, setTimelineView] = useState<{ seq: number; value: number }>();
  const [boardView, setBoardView] = useState<{ seq: number; zoom?: number; arrange?: boolean }>();
  const [monitorCommand, setMonitorCommand] = useState<{ mediaId: string; seq: number; target: 'source' | 'delivery'; position?: number; playing?: boolean }>();
  const handledView = useRef(new Map<string, number>());
  const [runView, setRunView] = useState<{ mediaId: string; runId: string; candidateId?: string; shotId?: string }>();
  const [openAssetRequest, setOpenAssetRequest] = useState<{ from: string; id: string }>();
  const video = useRef<HTMLVideoElement>(null);
  const outputVideo = useRef<HTMLVideoElement>(null);
  const stage = useRef<HTMLDivElement>(null);
  const importDialog = useRef<HTMLDialogElement>(null);
  const renameDialog = useRef<HTMLDialogElement>(null);
  const settingsDialog = useRef<HTMLDialogElement>(null);
  const helpDialog = useRef<HTMLDialogElement>(null);
  const retryDialog = useRef<HTMLDialogElement>(null);
  const previewDialog = useRef<HTMLDialogElement>(null);
  const recordsDialog = useRef<HTMLDialogElement>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const handledJob = useRef('');
  const liveRunSeen = useRef('');
  const sessionRef = useRef<Bootstrap | null>(null);
  const catalogTag = useRef<string | null>(null);
  const jobRef = useRef<Job | null>(null);
  const reconnecting = useRef(false);
  const { get: getBoard, set: setBoard } = useStoryboards();
  sessionRef.current = data;
  jobRef.current = job;
  const allMedia = useMemo(() => [...(data?.media ?? []), ...(data?.hidden_media ?? [])], [data?.media, data?.hidden_media]);
  const media = allMedia.find(m => m.id === activeId);
  const collaborative = data?.features?.collaborative_edit === true;
  const editor = useEditProjects(data?.token, activeId, collaborative, data?.features?.ag_ui === true, setError);
  const project = collaborative ? editor.project : undefined;
  useEffect(() => {
    if (route.view !== 'editor' || !data || editorVisible) return;
    let current = true;
    const open = async () => {
      try {
        if (route.projectId && !/^[a-f0-9]{32}$/i.test(route.projectId)) throw new Error('剪辑项目链接无效');
        let id = route.mediaId;
        if (route.projectId) {
          if (!collaborative) throw new Error('当前环境未启用项目管理');
          const target = await editor.switchTo(id || '', route.projectId, value => {
            if (!current) return false;
            if (!allMedia.some(item => item.id === value.media_id)) throw new Error('项目的原片暂不可用');
            return true;
          });
          id = target.media_id;
        }
        if (!current) return;
        const source = allMedia.find(item => item.id === id);
        if (!source) throw new Error('找不到该项目的原片');
        if (source.id !== activeId) chooseMedia(source, true, true);
        setRouteError(''); setResolvedRoute(routeKey); setVisitedEditor(true);
      } catch (error) {
        if (current) setRouteError(error instanceof Error ? error.message : '无法打开项目');
      }
    };
    void open();
    return () => { current = false; };
    // A route attempt is scoped to its URL and the current server instance.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [routeKey, data?.instance_id, data?.token, routeAttempt]);
  useEffect(() => {
    if (!editorVisible || !activeId) return;
    if (collaborative && (!project || project.media_id !== activeId)) return;
    const target = { view: 'editor' as const, mediaId: activeId, projectId: project?.id };
    lastEditor.current = target;
    if (project) rememberProject(project.id, activeId);
    if (studioLocationKey(routeRef.current) !== studioLocationKey(target)) navigate(target, true, true);
  }, [editorVisible, activeId, collaborative, project?.id, navigate]);
  const conversation = useProjectConversation(data?.token, project, setError);
  const workspaceId = project?.id || activeId;
  const projectRunning = ['running', 'pausing', 'cancelling', 'rendering'].includes(project?.run?.status || '');
  const filter = libraryQuery.trim().toLocaleLowerCase();
  const libraryMedia = useMemo(() => (libraryTab === 'archive' ? data?.hidden_media ?? [] : data?.media ?? []).filter(item =>
    `${item.name} ${item.filename}`.toLocaleLowerCase().includes(filter)), [data?.media, data?.hidden_media, filter, libraryTab]);
  const visibleLibraryTabs = libraryTabs.filter(([key]) => key !== 'archive' || libraryTab === 'archive' || data?.hidden_media?.length);
  const libraryRuns = useMemo(() => (data?.runs ?? []).filter(run => (!run.project_id || run.project_id === project?.id) &&
    `${run.request} ${run.task.query ?? ''}`.toLocaleLowerCase().includes(filter)), [data?.runs, filter, project?.id]);
  const libraryCount = libraryTab === 'history' ? libraryRuns.length : libraryMedia.length;
  const libraryPages = Math.max(1, Math.ceil(libraryCount / LIBRARY_PAGE_SIZE));
  const pageIndex = Math.min(libraryPage, libraryPages - 1);
  const libraryStart = pageIndex * LIBRARY_PAGE_SIZE;
  const currentRun = data?.runs.find(r => r.id === runId && r.media_id === activeId && (!r.project_id || r.project_id === project?.id));
  const legacyBoard = getBoard(activeId);
  const draft = project && editor.draft ? { ...getBoard(project.id), ...editor.draft, revision: String(project.revision),
    output: !editor.saving && project.delivery ? { revision: String(project.revision), media: project.delivery.media } : undefined } : legacyBoard;
  const placedClips = useMemo(() => timelineClips(draft.sequence, draft.shots, activeId), [draft.sequence, draft.shots, activeId]);
  const placedDuration = sequenceDuration(placedClips);
  const sequenceTracks = Math.max(draft.sequence?.tracks ?? 1, ...placedClips.map(clip => clip.track + 1));
  const sequenceLimit = draft.max_seconds ?? MAX_ASSEMBLY_SECONDS;
  const multitrack = Boolean(project && data?.features?.multitrack_edit);
  const sequenceSelected = placedClips.filter(clip => sequenceSelection.includes(clip.id));
  const selectionIds = sequenceSelected.map(clip => clip.id);
  const directSelection = placedClips.find(clip => clip.id === fineTuneId && !clip.shot_id);
  const preparedClips = previewPlaylist(placedClips, selectionIds);
  const previewDuration = sequenceDuration(preparedClips);
  const underCursor = directSelection ?? (sequencePreview
    ? clipAt(preparedClips, Math.min(sequenceCursor, Math.max(0, previewDuration - .001))) : undefined);
  const previewAsset = underCursor ? allMedia.find(item => item.id === underCursor.media_id) : undefined;
  const previewSourceTime = underCursor ? directSelection ? inspectedTime ?? directSelection.start
    : Math.min(underCursor.end - .001, underCursor.start + Math.max(0, sequenceCursor - underCursor.at)) : 0;
  const upcomingClip = sequencePreview && selectionIds.length > 1 && underCursor && !directSelection
    ? clipAt(preparedClips, endAt(underCursor) + .0001) : undefined;
  const upcomingAsset = upcomingClip && allMedia.find(item => item.id === upcomingClip.media_id);
  const timelineCursor = directSelection ? directSelection.at + Math.max(0, previewSourceTime - directSelection.start)
    : sequencePreview && selectionIds.length && underCursor
      ? (placedClips.find(clip => clip.id === underCursor.id)?.at ?? 0) + Math.max(0, sequenceCursor - underCursor.at) : sequenceCursor;
  const storyboardShot = draft.shots.find(shot => shot.id === storyboardShotId) || draft.shots[0];
  const boardPick = storyboardShot?.pick;
  const committedShot = project?.draft.shots.find(shot => shot.id === storyboardShot?.id);
  const shotEvidenceCurrent = storyboardShot && sameShotEvidence(committedShot, storyboardShot);
  const shotWork = shotEvidenceCurrent && storyboardShot ? project?.work[storyboardShot.id] : undefined;
  const projectEvents = editor.events.filter(e => e.run_id === project?.run?.id && e.seq <= (project?.event_seq ?? 0));
  const chatTurns = project ? conversation.turns.map(turn => ({
    id: turn.id, instruction: turn.instruction, scope: project.name, runId: turn.run_id ?? undefined,
    reply: turn.reply, modelReply: turn.model_reply, receipt: turn.receipt,
    status: turn.status, binding: turn.binding, execution: turn.execution_status,
    suggestion: turn.suggestion, attachments: turn.attachments,
  })) : chatByMedia[activeId] ?? [];
  const latestProgress = project?.run && ['running', 'rendering'].includes(project.run.status)
    ? [...projectEvents].reverse().find(event => editProgressTypes.has(event.type))?.message : undefined;
  const scopedBoard = Boolean(project);
  const batchKey = JSON.stringify([workspaceId, storyboardShot?.id, shotWork?.retrieval_id, project?.last_query_run,
    boardPick?.run_id, boardPick?.candidate_id, boardPick?.start, boardPick?.end]);
  const candidateBatches: { id: string; label: string }[] = [];
  if (scopedBoard) {
    for (const [id, label] of [[shotWork?.retrieval_id, '镜头检索'], [project?.last_query_run, '项目检索'],
      [boardPick?.run_id, '当前选片批次'], [currentRun?.id, '历史候选']] as const) {
      if (id && !candidateBatches.some(batch => batch.id === id)) candidateBatches.push({ id, label });
    }
  }
  const defaultBatch = shotWork?.retrieval_id || project?.last_query_run || boardPick?.run_id || (!storyboardShot ? currentRun?.id : '') || '';
  const candidateBatchId = scopedBoard
    ? candidateBatchChoice?.scope === batchKey && candidateBatches.some(b => b.id === candidateBatchChoice.id)
      ? candidateBatchChoice.id : defaultBatch
    : runId;
  const candidateRun = scopedBoard
    ? data?.runs.find(run => run.id === candidateBatchId && run.media_id === activeId && (!run.project_id || run.project_id === project?.id))
    : collaborative ? undefined : currentRun;
  const previewKey = JSON.stringify([batchKey, candidateBatchId]);
  const boardPreview = storyboardCandidatePreview?.scope === previewKey &&
    candidateRun?.candidates.some(c => c.candidate_id === storyboardCandidatePreview.candidateId) ? storyboardCandidatePreview : null;
  const selectedPoolCandidate = boardPreview?.candidateId || (boardPick?.run_id === candidateBatchId ? boardPick?.candidate_id : null);
  const boardOutput = draft.output?.revision === draft.revision ? draft.output.media : null;
  const output = historyPreview ? singleOutput ?? boardOutput : boardOutput ?? singleOutput;
  const isBoardOutput = Boolean(boardOutput && output === boardOutput);
  const viewingOutput = Boolean(output) && !showSource && !sequencePreview && !directSelection;
  const isBoardPick = (candidateKey: string) => boardPick?.run_id === candidateBatchId && boardPick?.candidate_id === candidateKey;
  const shotCheck = storyboardShot && shotEvidenceCurrent ? project?.checks[storyboardShot.id] : undefined;
  const poolVerdict = (c: Candidate) => isBoardPick(c.candidate_id) && project ? shotCheck ?? 'pending' : c.review_verdict;
  const isVerified = (verdict: string) => ['agent', 'manual', 'pass'].includes(verdict);
  const visibleCandidates = (candidateRun?.candidates ?? []).filter(c => !onlyReviewed || isVerified(poolVerdict(c)));
  const menuCandidate = candidatesOpen && candidateMenu?.batch === candidateBatchId
    ? visibleCandidates.find(candidate => candidate.candidate_id === candidateMenu.id) : undefined;
  const jobActive = job?.status === 'running' || job?.status === 'cancelling';
  const busy = jobActive || importing || submitting;
  const sourceDuration = media?.duration || 10;
  const total = media && loadedDuration?.id === media.id ? Math.min(loadedDuration.seconds, sourceDuration) : sourceDuration;
  const cutRange: [number, number] | undefined = boardPreview?.range || (boardPick ? [boardPick.start, boardPick.end] : undefined);
  const sourceRange: [number, number] = cutRange ?? [0, total];
  const sourcePlaybackStart = fineTuneId ? 0 : sourceRange[0];
  const sourcePlaybackEnd = fineTuneId ? total : sourceRange[1];
  const rangePreviewScope = JSON.stringify([previewKey, boardPreview?.candidateId]);
  const contextJob = job && (!job.scope?.project_id || job.scope.project_id === project?.id) &&
    (!job.media_id || job.media_id === activeId) && (!job.run || job.run.media_id === activeId) &&
    (!job.result?.run || job.result.run.id === runId) ? job : null;
  const viewContext = useRef({ runId, activeId, busy, projectId: project?.id });
  viewContext.current = { runId, activeId, busy, projectId: project?.id };

  useEffect(() => {
    setSequencePlaying(false); setDirectPlaying(false); setSequencePreview(false); setSequenceCursor(0);
    setSequenceSelection([]); setFineTuneId(undefined); setInspectedTime(undefined); setPreviewReady({});
    setTimelineView(undefined); setBoardView(undefined); setMonitorCommand(undefined);
    setCandidateMenu(undefined); setStoryboardCandidatePreview(null); setCandidateBatchChoice(undefined);
    setStoryboardShotId(''); setRunView(undefined); setOpenAssetRequest(undefined);
    if (project) {
      setRunId(''); setOutput(null); setDelivery(null); setArtifactId(''); setHistoryPreview(false);
    }
  }, [workspaceId]);

  useEffect(() => {
    if (!sequencePlaying || (previewAsset && underCursor && !previewReady[underCursor.id])) return;
    let last = performance.now();
    const timer = window.setInterval(() => {
      const now = performance.now(), delta = (now - last) / 1000;
      last = now;
      setSequenceCursor(at => Math.min(previewDuration, at + delta));
    }, 65);
    return () => clearInterval(timer);
  }, [sequencePlaying, previewDuration, previewAsset, underCursor?.id, previewReady]);

  useEffect(() => {
    if (sequencePlaying && sequenceCursor >= previewDuration) setSequencePlaying(false);
  }, [sequenceCursor, previewDuration, sequencePlaying]);

  useEffect(() => {
    if (editorVisible && collaborative && activeId) {
      const local = getBoard(activeId);
      void editor.open(activeId, { prompt: local.prompt, max_seconds: null, shots: local.shots }).catch(e => setError(e.message));
    }
    // The project hook deduplicates opens; local canvas motion is not a project change.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [editorVisible, collaborative, activeId, data?.instance_id]);

  useEffect(() => {
    if (!scopedBoard || !candidateBatchId || candidateBatchId === currentRun?.id) return;
    let active = true;
    const controller = new AbortController();
    setUnavailableBatch('');
    void fetch(`/api/runs/${encodeURIComponent(candidateBatchId)}`, {
      signal: AbortSignal.any([controller.signal, AbortSignal.timeout(5000)]),
    }).then(async response => {
      if (!response.ok) throw new Error('候选记录不可用');
      const loaded: Run = await response.json();
      if (!active) return;
      if (loaded.id !== candidateBatchId || loaded.media_id !== activeId) throw new Error('候选不属于当前素材');
      setData(old => old ? { ...old, runs: [loaded, ...old.runs.filter(r => r.id !== loaded.id)] } : old);
    }).catch(() => { if (active) setUnavailableBatch(candidateBatchId); });
    return () => { active = false; controller.abort(); };
  }, [scopedBoard, activeId, candidateBatchId, currentRun?.id]);
  const selectRun = useCallback((run: Run, fromHistory = false) => {
    setSequencePreview(false); setSequencePlaying(false); setDirectPlaying(false);
    setSequenceSelection([]); setFineTuneId(undefined); setInspectedTime(undefined);
    setShowSource(false);
    setHistoryPreview(fromHistory);
    setStoryboardCandidatePreview(null);
    setActiveId(run.media_id); setRunId(run.id);
    const saved = run.delivery;
    setArtifactId(run.latest_artifact_id || saved?.id || '');
    const c = run.candidates.find(c => c.candidate_id === run.active_candidate_id) || run.candidates.find(c => c.candidate_id === saved?.candidate_id) || run.candidates[0];
    const range = c ? restoreRange(run.media_id, run.id, c) : [0, 10] as [number, number];
    setOutput(saved?.media || null); setDelivery(saved || null); setPosition(range[0]); setRulerAnchor(range[0]);
  }, []);

  const reconnect = useCallback(async (catalogOnly = false) => {
    if (reconnecting.current) return;
    reconnecting.current = true;
    try {
      const response = await fetch('/api/bootstrap', {
        signal: AbortSignal.timeout(5000), cache: 'no-store',
        headers: catalogTag.current ? { 'If-None-Match': catalogTag.current } : {},
      });
      if (response.status === 304) { setConnection('connected'); return; }
      if (!response.ok) throw new Error('本地服务暂未连接');
      const next: Bootstrap = await response.json();
      catalogTag.current = response.headers.get('ETag');
      const previous = sessionRef.current;
      const restarted = previous && previous.instance_id !== next.instance_id;
      sessionRef.current = next;
      setData(next); setConnection('connected');
      if (catalogOnly && previous && !restarted) return;
      if (!previous && routeRef.current.view === 'editor' && !routeRef.current.projectId && !routeRef.current.mediaId) {
        const visibleRun = next.runs.find(run => next.media.some(item => item.id === run.media_id));
        if (visibleRun) selectRun(visibleRun); else if (next.media[0]) setActiveId(next.media[0].id);
      }
      const priorJob = jobRef.current;
      let recovered = next.active_job || (!previous ? next.latest_job : null);
      if (!previous && routeRef.current.view === 'home' && next.active_job?.media_id) {
        navigate({ view: 'editor', mediaId: next.active_job.media_id, projectId: next.active_job.scope?.project_id }, true);
      }
      if (restarted && priorJob && !recovered) {
        if (next.latest_job?.id === priorJob.id) recovered = next.latest_job;
        else {
          const response = await fetch(`/api/jobs/${priorJob.id}`, { signal: AbortSignal.timeout(5000) });
          if (response.ok) recovered = await response.json() as Job;
          else if (response.status !== 404) throw new Error('原任务状态暂不可用');
        }
      }
      if (recovered) {
        if (recovered.scope?.project_id && previous && viewContext.current.projectId !== recovered.scope.project_id) return;
        if (previous && !restarted && recovered.kind === 'collaborative_edit' && recovered.media_id === viewContext.current.activeId) return;
        setJob(recovered);
        const run = recovered.result?.run || recovered.run || next.runs.find(r => r.id === recovered.run_id);
        const target = routeRef.current;
        const restoreView = target.view === 'editor'
          && (!target.mediaId || target.mediaId === recovered.media_id)
          && (!target.projectId || target.projectId === recovered.scope?.project_id)
          && (!previous || ['running', 'cancelling'].includes(recovered.status) || Boolean(priorJob && ['running', 'cancelling'].includes(priorJob.status)));
        if (restoreView && recovered.media_id && (recovered.kind.startsWith('storyboard_') || recovered.kind === 'collaborative_edit')) {
          const sourceRun = next.runs.find(item => item.media_id === recovered.media_id);
          if (sourceRun) selectRun(sourceRun);
          else { setActiveId(recovered.media_id); setRunId(''); setOutput(null); setDelivery(null); setPosition(0); setRulerAnchor(0); }
        } else if (restoreView && run) selectRun(run);
        else if (restoreView && recovered.media_id) { setActiveId(recovered.media_id); setRunId(''); setOutput(null); setDelivery(null); setPosition(0); setRulerAnchor(0); }
      } else if (restarted && jobRef.current && ['running', 'cancelling'].includes(jobRef.current.status)) {
        setJob({ ...jobRef.current, status: 'interrupted', stage: '服务重启，未找到原任务', can_retry: false });
      }
      if (restarted) setNotice('服务已重新连接；未自动重跑任务');
    } catch { setConnection('reconnecting'); }
    finally { reconnecting.current = false; }
  }, [selectRun, navigate]);

  const post = useCallback(async (path: string, body: unknown) => {
    let response: Response;
    try {
      response = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Studio-Token': sessionRef.current?.token || '' }, body: JSON.stringify(body), signal: AbortSignal.timeout(15000) });
    } catch (error) {
      setConnection('reconnecting'); void reconnect();
      throw new Error(connectionFailure(error, true));
    }
    if (response.status === 403) {
      await reconnect();
      throw new Error('本地连接凭证已刷新，请确认任务状态后重新操作');
    }
    return readStudioJson<any>(response);
  }, [reconnect]);

  async function updateAsset(item: Media, changes: { favorite?: boolean; name?: string; hidden?: boolean }) {
    if (savingFavorite !== null) return false;
    if ('hidden' in changes && !data?.hidden_media) { setError('请重启服务以启用素材移除和恢复'); return false; }
    setSavingFavorite(item.id);
    try {
      const { media: updated } = await post(`/api/media/${item.id}/preferences`, changes) as { media: Media };
      setData(old => {
        if (!old) return old;
        const rows = old.media.filter(row => row.id !== updated.id);
        const hidden = old.hidden_media?.filter(row => row.id !== updated.id);
        if (updated.library_hidden) hidden?.unshift(updated);
        else rows.push(updated);
        rows.sort((a,b) => Number(Boolean(b.favorite)) - Number(Boolean(a.favorite)) || (b.updated_at ?? 0) - (a.updated_at ?? 0));
        return { ...old, media: rows, hidden_media: hidden };
      });
      if (changes.hidden !== undefined) setNotice(changes.hidden ? '已移出素材库，原视频未删除' : '已恢复到素材库');
      return true;
    } catch (e) { setError(e instanceof Error ? e.message : '无法修改素材'); return false; }
    finally { setSavingFavorite(null); }
  }

  function toggleFavorite(item: Media) { return updateAsset(item, { favorite: !item.favorite }); }

  function openRangePreview() {
    if (!media || media.duration <= 0) return;
    const useTrim = Boolean(cutRange);
    const start = Math.min(Math.max(0, useTrim ? sourceRange[0] : video.current?.currentTime ?? position), Math.max(0, media.duration - .1));
    const end = Math.min(media.duration, start + 30, useTrim && sourceRange[1] > start ? sourceRange[1] : media.duration);
    openSourcePreview(start, end);
  }

  function openSourcePreview(start: number, end: number) {
    if (!media) return;
    end = Math.min(end, start + 30, media.duration);
    if (end <= start) return;
    video.current?.pause();
    setPreviewError('');
    setPreviewRange({ url: `/api/preview/${media.id}?start=${start}&end=${end}`, start, end, scope: rangePreviewScope });
    previewDialog.current?.showModal();
  }

  useEffect(() => {
    void reconnect();
    const timer = setInterval(() => { if (!jobRef.current || !['running', 'cancelling'].includes(jobRef.current.status)) void reconnect(); }, 8000);
    return () => clearInterval(timer);
  }, [reconnect]);

  useEffect(() => {
    if (!glass) return;
    const refresh = () => window.LiquidGlass?.refresh();
    if (!document.querySelector('script[data-glass]')) {
      const script = document.createElement('script'); script.src = '/liquid-glass.js'; script.dataset.glass = 'true'; script.onload = refresh; document.body.appendChild(script);
    }
    const studio = document.querySelector('.studio');
    const uninitialized = '.lg:not([data-lg])';
    let frame = 0;
    const schedule = () => {
      if (!frame) frame = requestAnimationFrame(() => { frame = 0; refresh(); });
    };
    const observer = new MutationObserver(records => {
      if (records.some(record => Array.from(record.addedNodes).some(node => node instanceof Element &&
        (node.matches(uninitialized) || node.querySelector(uninitialized))))) schedule();
    });
    if (studio) observer.observe(studio, { childList: true, subtree: true });
    schedule();
    return () => { observer.disconnect(); cancelAnimationFrame(frame); };
  }, [glass]);

  useEffect(() => {
    if (!job?.run || job.status !== 'running' || liveRunSeen.current === job.run.id) return;
    liveRunSeen.current = job.run.id;
    const next = job.run;
    setData(old => old ? { ...old, runs: [next, ...old.runs.filter(r => r.id !== next.id)] } : old);
    selectRun(next);
  }, [job, selectRun]);

  useEffect(() => {
    if (!media || media.id !== unsupportedMedia || viewingOutput) return;
    const timer = window.setTimeout(() => setStill({ id: media.id, at: position }), 180);
    return () => window.clearTimeout(timer);
  }, [media, position, unsupportedMedia, viewingOutput]);

  useEffect(() => {
    if (video.current) video.current.playbackRate = speed;
    if (outputVideo.current) outputVideo.current.playbackRate = speed;
  }, [speed]);

  useEffect(() => { setPlaying(false); setOutputPlaying(false); setOutputPosition(0); }, [viewingOutput, activeId, output?.id]);

  useEffect(() => {
    if (!notice) return; const timer = setTimeout(() => setNotice(''), 6000); return () => clearTimeout(timer);
  }, [notice]);

  useEffect(() => {
    const artifact = currentRun?.deliveries?.find(item => item.id === artifactId);
    if (!artifact) return;
    setOutput(artifactMedia(artifact));
    setDelivery(artifact.media ? { ...artifact, media: artifact.media } : null);
  }, [currentRun?.deliveries, artifactId]);

  useEffect(() => {
    if (!job || !['running', 'cancelling'].includes(job.status)) return;
    let active = true;
    let pending = false;
    const poll = async () => {
      if (pending) return;
      pending = true;
      try {
        const response = await fetch(`/api/jobs/${job.id}`, { signal: AbortSignal.timeout(5000) });
        if (response.status === 404) {
          const refresh = await fetch('/api/bootstrap', { signal: AbortSignal.timeout(5000) });
          if (!refresh.ok) throw new Error('服务不可用');
          const latest: Bootstrap = await refresh.json();
          if (active) {
            sessionRef.current = latest; setData(latest); setConnection('connected');
            setJob(latest.active_job || { ...job, status: 'interrupted', stage: '当前服务未找到原任务，未自动重跑', can_retry: false });
          }
          return;
        }
        if (!response.ok) throw new Error('服务暂不可用');
        const result: Job = await response.json();
        if (active) {
          if (result.instance_id && result.instance_id !== sessionRef.current?.instance_id) await reconnect();
          setConnection('connected'); setJob(result);
        }
      } catch { if (active) setConnection('reconnecting'); }
      finally { pending = false; }
    };
    void poll();
    const timer = setInterval(poll, 1500); return () => { active = false; clearInterval(timer); };
  }, [job?.id, job?.status, reconnect]);

  useEffect(() => {
    if (!job || ['running', 'cancelling'].includes(job.status) || handledJob.current === job.id) return;
    handledJob.current = job.id;
    if (job.kind === 'collaborative_edit') {
      if (job.status === 'failed' && (!job.scope?.project_id || job.scope.project_id === viewContext.current.projectId)) {
        setError(job.error || '剪辑任务未完成');
      }
      return;
    }
    if (job.status !== 'complete') {
      if (job.run) {
        const next = job.run;
        setData(old => old ? { ...old, runs: [next, ...old.runs.filter(r => r.id !== next.id)] } : old);
        selectRun(next);
      }
      if (job.status === 'failed') setError(job.error || '任务未完成');
      else setNotice(job.status === 'cancelled' ? '已停止，已有记录和文件保留' : '任务已中断，未自动重跑');
      return;
    }
    if (job.kind === 'storyboard_plan' && job.media_id && job.result?.storyboard) {
      const plan = job.result.storyboard;
      setBoard(job.media_id, current => current.planJob === job.id ? current : {
        revision: crypto.randomUUID(), planJob: job.id, prompt: job.request || '',
        shots: plan.shots.map(shot => ({ ...shot, id: crypto.randomUUID(), pick: null })),
      });
      setNotice(job.result.message || '分镜计划已生成');
      return;
    }
    if (job.kind === 'storyboard_export') {
      const media = job.result?.media;
      const revision = job.result?.storyboard_revision;
      if (job.media_id && media && revision) {
        setBoard(job.media_id, current => current.revision !== revision ? current : { ...current, output: { revision, media } });
        if (viewContext.current.activeId === job.media_id) { setHistoryPreview(false); setShowSource(false); }
      } else if (job.media_id) {
        setBoard(job.media_id, current => current.output?.revision === revision ? { ...current, output: undefined } : current);
      }
      setNotice(job.result?.message || '分镜导出完成');
      return;
    }
    if (job.result?.run) {
      const next = job.result.run;
      setData(old => old ? { ...old, runs: [next, ...old.runs.filter(r => r.id !== next.id)] } : old);
      selectRun(next);
    }
    if (job.result?.media) {
      const out = job.result.media;
      setOutput(out);
      const artifact = job.result.run?.deliveries?.find(item => item.media?.id === out.id);
      setDelivery(artifact ? { ...artifact, media: out } : { media: out, reviewed: Boolean(job.result.reviewed), candidate_id: job.result.candidate_id || '', start: job.result.start, end: job.result.end });
      if (artifact) setArtifactId(artifact.id);
      if (job.result.start !== undefined) {
        setPosition(job.result.start); setRulerAnchor(job.result.start);
      }
    }
    setNotice(job.result?.message || '任务已完成');
  }, [job, selectRun, setBoard]);

  const seek = useCallback((at: number, anchor = true) => {
    const value = Math.max(0, Math.min(total, at));
    if (video.current) video.current.currentTime = value;
    setPosition(value);
    if (anchor) setRulerAnchor(value);
  }, [total]);

  const shownPick = useRef('');
  const sourcePickKey = JSON.stringify([activeId, storyboardShot?.id, boardPick?.run_id, boardPick?.candidate_id, Boolean(boardPick)]);
  useEffect(() => {
    if (viewingOutput || boardPreview || shownPick.current === sourcePickKey) return;
    shownPick.current = sourcePickKey;
    if (boardPick) { video.current?.pause(); seek(boardPick.start); }
  }, [viewingOutput, boardPreview, boardPick, sourcePickKey, seek]);

  useEffect(() => {
    if (previewRange?.scope !== undefined && previewRange.scope !== rangePreviewScope) {
      previewDialog.current?.close();
      setPreviewRange(null);
    }
  }, [previewRange, rangePreviewScope]);

  function seekSource(at: number, anchor = true, keepFineTune = false) {
    if (!media) return;
    if (!keepFineTune) stopSequencePreview();
    setShowSource(true);
    video.current?.pause();
    seek(at, anchor);
  }

  const seekOutput = useCallback((at: number) => {
    if (!outputVideo.current || !output) return;
    const value = Math.max(0, Math.min(output.duration, at));
    outputVideo.current.currentTime = value;
    setOutputPosition(value);
  }, [output]);

  async function chooseArtifact(id: string) {
    if (!currentRun || busy || loadingArtifact) return;
    setLoadingArtifact(true);
    const context = { runId, activeId };
    try {
      const response = await fetch(`/api/runs/${runId}`, { signal: AbortSignal.timeout(5000) });
      const refreshed = await response.json() as Run & { error?: string };
      if (!response.ok) throw new Error(refreshed.error || '成片记录暂不可用');
      if (viewContext.current.runId !== context.runId || viewContext.current.activeId !== context.activeId || viewContext.current.busy) return;
      const artifact = refreshed.deliveries?.find(item => item.id === id);
      if (!artifact) throw new Error('该版本记录不存在，请重新选择');
      setData(old => old ? { ...old, runs: old.runs.map(run => run.id === refreshed.id ? refreshed : run) } : old);
      setArtifactId(id); setOutput(artifactMedia(artifact)); setDelivery(artifact.media ? { ...artifact, media: artifact.media } : null);
      setHistoryPreview(true); setShowSource(false); setError('');
    } catch (e) { setError((e as Error).message); }
    finally { setLoadingArtifact(false); }
  }

  function applyArtifactRange(artifact: Artifact) {
    if (busy || artifact.source_current === false || artifact.start === undefined || artifact.end === undefined) return;
    const target = currentRun?.candidates.find(item => item.candidate_id === artifact.candidate_id);
    if (!currentRun || !target || artifact.start < 0 || artifact.end > total || artifact.start >= artifact.end) return;
    if (storyboardShot?.locked) { setError('请先解锁当前镜头'); return; }
    applyCutRange([artifact.start, artifact.end], { run_id: currentRun.id, candidate_id: target.candidate_id });
    seekSource(artifact.start);
    recordsDialog.current?.close();
  }

  const togglePlay = useCallback(async () => {
    const player = viewingOutput ? outputVideo.current : video.current;
    if (!player) return;
    try {
      if (!player.paused) { player.pause(); return; }
      if (!viewingOutput && (player.currentTime >= sourcePlaybackEnd - .05 || player.currentTime < sourcePlaybackStart - .05)) seek(sourcePlaybackStart);
      await player.play();
    }
    catch { setError('浏览器无法播放该视频编码。可尝试 MP4（H.264）素材。'); }
  }, [viewingOutput, seek, sourcePlaybackStart, sourcePlaybackEnd]);

  useEffect(() => {
    const keydown = (e: KeyboardEvent) => {
      if (!editorVisible) return;
      const target = e.target as HTMLElement;
      if (target.closest('input, textarea, select, dialog, [contenteditable], [role="slider"], .storyboard-canvas, .video-timeline') || document.querySelector('dialog[open]')) return;
      if (sequencePreview) return;
      if (e.code === 'Space' && !target.closest('button, a, summary') && (viewingOutput ? output : media)) { e.preventDefault(); void togglePlay(); }
      if (e.code === 'ArrowLeft' || e.code === 'ArrowRight') {
        if (!(viewingOutput ? output : media)) return;
        e.preventDefault();
        const step = e.code === 'ArrowLeft' ? -1 : 1;
        if (viewingOutput) seekOutput(outputPosition + step); else seek(position + step);
      }
    };
    window.addEventListener('keydown', keydown); return () => window.removeEventListener('keydown', keydown);
  }, [editorVisible, togglePlay, position, outputPosition, seek, seekOutput, viewingOutput, output, media, sequencePreview]);

  function chooseMedia(item: Media, fromAgent = false, preserveRoute = false) {
    if (busy && !fromAgent) return;
    setJob(null); setActiveId(item.id); setOutput(null); setDelivery(null); setArtifactId(''); setPosition(0); setRulerAnchor(0); setHistoryPreview(false);
    setStoryboardCandidatePreview(null);
    setCandidateBatchChoice(undefined);
    const existing = collaborative ? undefined : data?.runs.find(r => r.media_id === item.id);
    if (existing) selectRun(existing); else setRunId('');
    if (!preserveRoute && item.id !== activeId && routeRef.current.view === 'editor') navigate({ view: 'editor', mediaId: item.id }, false, true);
  }

  function enterProject(created: EditProject) {
    const source = allMedia.find(item => item.id === created.media_id);
    if (!source) throw new Error('项目的原片暂不可用');
    if (source.id !== activeId) chooseMedia(source, true, true);
    navigate({ view: 'editor', mediaId: source.id, projectId: created.id }, false, true);
  }

  function chooseCandidate(c: Candidate) {
    if (boardPick && isBoardPick(c.candidate_id)) {
      setStoryboardCandidatePreview(null);
      seekSource(boardPick.start);
      return;
    }
    const range = restoreRange(activeId, candidateBatchId, c);
    setStoryboardCandidatePreview({ scope: previewKey, candidateId: c.candidate_id, range });
    seekSource(range[0]);
  }

  function editStoryboard(change: (shots: StoryboardShot[]) => StoryboardShot[]) {
    if (!media || (!collaborative && busy) || (collaborative && !project)) return;
    if (project) {
      editor.edit(activeId, current => {
        const shots = change(current.shots);
        return shots === current.shots ? current : { ...current, shots };
      });
      return;
    }
    setBoard(activeId, current => {
      const shots = change(current.shots);
      if (shots === current.shots) return current;
      const positions = current.positions
        ? Object.fromEntries(Object.entries(current.positions).filter(([id]) => shots.some(shot => shot.id === id)))
        : undefined;
      return { ...current, shots, positions, revision: crypto.randomUUID() };
    });
  }

  const layoutStoryboard = useCallback((points: BoardPositions) => {
    setBoard(workspaceId, current => {
      const positions = { ...current.positions };
      let changed = false;
      for (const [id, point] of Object.entries(points)) {
        if (positions[id]?.x === point.x && positions[id]?.y === point.y) continue;
        positions[id] = point;
        changed = true;
      }
      return changed ? { ...current, positions } : current;
    });
  }, [workspaceId, setBoard]);

  function selectStoryboardShot(id: string) {
    stopSequencePreview();
    setStoryboardShotId(id);
    setStoryboardCandidatePreview(null);
    setCandidateBatchChoice(undefined);
    setShowSource(true);
    const pick = draft.shots.find(shot => shot.id === id)?.pick;
    if (pick) seek(pick.start);
  }


  function assignStoryboardPick(runKey: string, candidateKey: string, target: DropTarget = {}) {
    if ((!collaborative && busy) || !media) return;
    const run = data?.runs.find(item => item.id === runKey && item.media_id === activeId);
    const source = run?.candidates.find(item => item.candidate_id === candidateKey);
    if (!run || !source) return;
    const pick = boardPick?.run_id === run.id && boardPick.candidate_id === source.candidate_id ? boardPick
      : { run_id: run.id, candidate_id: source.candidate_id, start: source.start_seconds, end: source.end_seconds };
    if (pick.end - pick.start < .099999) { setError('分镜素材至少需要 0.1 秒'); return; }
    const assigned = target.assignId ? draft.shots.find(shot => shot.id === target.assignId) : undefined;
    if (assigned) {
      editStoryboard(shots => shots.map(shot => shot.id === assigned.id ? { ...shot, pick } : shot));
      setStoryboardShotId(assigned.id);
    } else {
      if (draft.shots.length >= MAX_SHOTS) { setError(`最多可编排 ${MAX_SHOTS} 个镜头，请拖到已有镜头上替换`); return; }
      const shot = {
        ...blankShot((run.request || '').trim().slice(0, 80) || `镜头 ${draft.shots.length + 1}`),
        target: (run.request || '').slice(0, 400), visual_query_en: run.task.visual_query_en || '', pick,
      };
      editStoryboard(shots => {
        const next = [...shots];
        const before = target.beforeId ? next.findIndex(item => item.id === target.beforeId) : -1;
        next.splice(before < 0 ? next.length : before, 0, shot);
        return next;
      });
      if (target.position) layoutStoryboard({ [shot.id]: target.position });
      setStoryboardShotId(shot.id);
    }
    setStoryboardCandidatePreview(null);
    seekSource(pick.start);
  }

  const dropOnStoryboard: BoardDrop = (event, target) => {
    const payload = readStoryboardDrop(event);
    if (!payload || (!collaborative && busy)) return;
    if (payload.kind === 'shot') {
      if (target.position) layoutStoryboard({ [payload.shotId]: target.position });
      else editStoryboard(shots => reorderShots(shots, payload.shotId, target.beforeId));
    } else if (payload.kind === 'candidate') assignStoryboardPick(payload.runId, payload.candidateId, target);
  };

  async function submitStoryboardJob(path: string, fields: Record<string, unknown>) {
    if (!media || busy) return;
    setSubmitting(true);
    setError('');
    try {
      const { job: next } = await post(path, { media_id: activeId, ...fields });
      setJob(next);
      return next as Job;
    } catch (err) { setError((err as Error).message); }
    finally { setSubmitting(false); }
  }


  function exportStoryboard() {
    if (project) {
      if (!window.confirm(`确认导出当前第 ${project.revision} 版？`)) return;
      void projectAction('confirm-export', { confirmed: true }, project.revision);
      return;
    }
    if (!window.confirm('确认导出当前分镜？')) return;
    void submitStoryboardJob('/api/storyboard/export', {
      revision: draft.revision,
      confirm_export: true,
      shots: draft.shots.map((shot, i) => ({ title: shot.title.trim() || `镜头 ${i + 1}`, required: shot.required, pick: shot.pick })),
    });
  }

  async function projectAction(path: string, fields: Record<string, unknown>, approvedRevision?: number) {
    setError('');
    try { return await editor.action(activeId, path, fields, approvedRevision); }
    catch (e) { setError((e as Error).message); }
  }

  async function sendInstruction(instruction: string, target: InstructionTarget) {
    const { shot, clipIds } = target;
    const record = (reply?: string, runId?: string) => {
      const turn = { id: crypto.randomUUID(), instruction, scope: shot?.title || '整条序列', reply, runId };
      setChatByMedia(previous => ({ ...previous, [activeId]: [...(previous[activeId] ?? []), turn].slice(-12) }));
    };
    if (project && /^我已核对当前镜头[。！!]?$/u.test(instruction.trim())) {
      const linked = clipIds.length === 1 ? placedClips.find(clip => clip.id === clipIds[0])?.shot_id : undefined;
      const reviewShot = shot ?? (linked ? draft.shots.find(item => item.id === linked) : undefined);
      if (!reviewShot?.pick) { setError('请选中一个已选片的分镜'); return false; }
      if (boardPreview) { setError('当前显示的是候选预览，请先选中已编排的镜头'); return false; }
      const saved = await projectAction('commands', { op: 'verify_manual', shot_id: reviewShot.id, confirmed: true,
        chat_instruction: instruction }, project.revision);
      return Boolean(saved);
    }
    if (!window.confirm('授权本次云端解析与必要的候选复核？本轮正常结束后，项目 Wiki 最多额外调用一次云端模型刷新摘要。')) return false;
    if (project) {
      const next = await projectAction('runs', {
        mode: 'tools', query: instruction, shot_id: shot?.id, auto_route: true, allow_cloud: true,
        focused_clips: clipIds, sequence_playhead: Math.max(0, Math.min(placedDuration, timelineCursor)),
      }, project.revision);
      return Boolean(next);
    }
    const next = await submitStoryboardJob('/api/storyboard/plan', { query: instruction, allow_cloud: true });
    if (next) record('分镜任务已提交');
    return Boolean(next);
  }

  function applyCutRange([start, end]: [number, number], source?: { run_id: string; candidate_id: string }) {
    if (!media || start < 0 || end > total + 1e-6 || end - start < .099999 || storyboardShot?.locked) return;
    const sourcePick = source ?? (boardPreview && candidateBatchId ? { run_id: candidateBatchId, candidate_id: boardPreview.candidateId } : boardPick);
    const pick = { run_id: sourcePick?.run_id ?? null, candidate_id: sourcePick?.candidate_id ?? null, start, end };
    const shot = storyboardShot;
    if (shot) {
      shownPick.current = JSON.stringify([activeId, shot.id, pick.run_id, pick.candidate_id, true]);
      editStoryboard(shots => {
        const index = shots.findIndex(item => item.id === shot.id && !item.locked && sameShotEvidence(shot, item));
        if (index < 0) return shots;
        return shots.map((item, i) => i === index ? { ...item, pick } : item);
      });
    } else {
      const first = { ...blankShot('镜头 1'), pick };
      shownPick.current = JSON.stringify([activeId, first.id, pick.run_id, pick.candidate_id, true]);
      editStoryboard(shots => shots.length ? shots : [first]);
      setStoryboardShotId(first.id);
    }
    setStoryboardCandidatePreview(null);
    setShowSource(true);
  }

  async function stopJob() {
    if (!job || !jobActive || job.status === 'cancelling' || stopping) return;
    setStopping(true); setError('');
    try { setJob(await post(`/api/jobs/${job.id}/cancel`, {})); }
    catch (e) { setError((e as Error).message); }
    finally { setStopping(false); }
  }

  async function retryJob() {
    if (!job?.can_retry || busy || (job.requires_cloud && !retryConsent)) return;
    setSubmitting(true); setError('');
    try {
      if (['review', 'export', 'storyboard_export'].includes(job.kind) && !window.confirm('确认重新导出？')) return;
      const { job: submitted } = await post(`/api/jobs/${job.id}/retry`, { allow_cloud: retryConsent, confirm_export: true });
      setJob(submitted); retryDialog.current?.close(); setRetryConsent(false);
    } catch (e) { setError((e as Error).message); }
    finally { setSubmitting(false); }
  }

  async function importMedia(file?: File) {
    if (!data || connection !== 'connected') { setError('请先连接本地服务'); return; }
    setImporting(true); setError('');
    try {
      let result;
      if (file) {
        if (!file.size || file.size > 4 * 1024 ** 3) throw new Error('文件为空或超过 4 GB。大视频请通过本地路径导入。');
        let response: Response;
        try {
          response = await fetch('/api/import/upload', { method: 'POST', headers: { 'X-Studio-Token': data?.token || '', 'X-Filename-Encoded': encodeURIComponent(file.name) }, body: file });
        } catch (error) { throw new Error(connectionFailure(error, true)); }
        result = await readStudioJson<{ media: Media }>(response);
      } else result = await post('/api/import/path', { path: importPath });
      const item: Media = result.media;
      setData(old => old ? { ...old, media: [...old.media.filter(m => m.id !== item.id), item],
        hidden_media: old.hidden_media?.filter(m => m.id !== item.id) } : old);
      setJob(null); setActiveId(item.id); setRunId(''); setOutput(null); setDelivery(null); setArtifactId(''); setPosition(0); setRulerAnchor(0); setHistoryPreview(false); setShowSource(true);
      if (routeRef.current.view === 'editor') navigate({ view: 'editor', mediaId: item.id }, false, true);
      importDialog.current?.close(); setNotice('素材已加入本地工作台');
    } catch (e) { setError((e as Error).message); }
    finally { setImporting(false); }
  }

  const modal = (ref: React.RefObject<HTMLDialogElement | null>, title: string, content: ReactNode, onClose?: () => void) => <dialog ref={ref} className="workbench-dialog" aria-label={title} onClose={onClose} onClick={e => { if (e.target === e.currentTarget) e.currentTarget.close(); }}><div className="dialog-head"><h2>{title}</h2><IconButton quiet label="关闭窗口" onClick={() => ref.current?.close()}><X size={20}/></IconButton></div>{content}</dialog>;

  function selectLibraryTab(next: LibraryTab) {
    if (next === libraryTab) return;
    setLibraryTab(next);
    setAssetMenu(undefined);
    setLibraryQuery('');
    setLibraryPage(0);
  }

  function stopSequencePreview() {
    setSequencePreview(false); setSequencePlaying(false); setDirectPlaying(false); setSequenceSelection([]); setFineTuneId(undefined); setInspectedTime(undefined);
  }

  function setClipReady(id: string, ready: boolean) {
    setPreviewReady(current => current[id] === ready ? current : { ...current, [id]: ready });
  }

  function seekSequence(time: number) {
    video.current?.pause(); outputVideo.current?.pause();
    setSequencePreview(true); setSequencePlaying(false); setDirectPlaying(false); setFineTuneId(undefined); setInspectedTime(undefined);
    setSequenceCursor(Math.max(0, Math.min(previewDuration, time)));
  }

  function seekTimeline(time: number) {
    const item = clipAt(sequenceSelected, time);
    if (item) {
      const relative = preparedClips.find(clip => clip.id === item.id)?.at ?? 0;
      seekSequence(relative + time - item.at);
      return;
    }
    if (selectionIds.length) setSequenceSelection([]);
    video.current?.pause(); outputVideo.current?.pause();
    setSequencePreview(true); setSequencePlaying(false); setDirectPlaying(false); setFineTuneId(undefined); setInspectedTime(undefined); setSequenceCursor(time);
  }

  function toggleSequence() {
    if (!previewDuration) return;
    video.current?.pause(); outputVideo.current?.pause();
    if (sequenceCursor >= previewDuration - .001) setSequenceCursor(0);
    setSequencePreview(true); setDirectPlaying(false); setFineTuneId(undefined); setInspectedTime(undefined); setSequencePlaying(value => !value);
  }

  function selectSequenceClip(clip: VisibleClip, additive = false) {
    if (clip.shot_id) setStoryboardShotId(clip.shot_id);
    setStoryboardCandidatePreview(null); setCandidateBatchChoice(undefined);
    seekSequence(0);
    setSequenceSelection(current => !additive ? [clip.id] : current.includes(clip.id)
      ? current.filter(id => id !== clip.id) : [...current, clip.id]);
  }

  function fineTuneClip(clip: VisibleClip) {
    setDirectPlaying(false);
    const selected = [clip.id];
    if (clip.shot_id) {
      selectStoryboardShot(clip.shot_id);
      setSequenceCursor(0);
    } else {
      video.current?.pause(); outputVideo.current?.pause();
      setSequencePreview(false); setSequencePlaying(false); setShowSource(true); setSequenceCursor(0);
      setInspectedTime(clip.start);
    }
    setSequenceSelection(selected); setFineTuneId(clip.id);
  }

  function editTimeline(sequence: EditTimeline, shotEdit?: ShotTimelineEdit, split?: TimelineSplit) {
    if (!multitrack || sequence.clips.length > MAX_VIDEO_CLIPS) return;
    editor.edit(activeId, current => {
      const target = shotEdit && current.shots.find(shot => shot.id === shotEdit.id);
      if (shotEdit && (!target?.pick || target.locked)) return current;
      const range = shotEdit?.range;
      const shots = !shotEdit ? current.shots : range
        ? current.shots.map(shot => shot.id === shotEdit.id && shot.pick
          ? { ...shot, pick: { ...shot.pick, start: range[0], end: range[1] } } : shot)
        : current.shots.filter(shot => shot.id !== shotEdit.id);
      return { ...current, sequence, shots };
    }, split ? { split } : undefined);
    if (fineTuneId && !sequence.clips.some(clip => clip.id === fineTuneId)) stopSequencePreview();
    else setSequenceSelection(current => current.filter(id => sequence.clips.some(clip => clip.id === id)));
  }

  function dropTimeline(payload: StoryboardDrag, track: number, at: number) {
    if (!multitrack || placedClips.length >= MAX_VIDEO_CLIPS || sequenceLimit - at < MIN_CLIP) return;
    let clip: SourceClip | undefined;
    if (payload.kind === 'media') {
      const item = data?.media.find(item => item.id === payload.mediaId);
      if (!item) return;
      const length = item.duration <= sequenceLimit - at ? item.duration : Math.min(10, sequenceLimit - at, item.duration);
      if (length < MIN_CLIP) return;
      if (length < item.duration) setNotice('已加入长素材开头，可拖动切点调整');
      clip = { id: crypto.randomUUID(), track, at, media_id: item.id, title: item.name.slice(0, 160), start: 0, end: length };
    } else if (payload.kind === 'candidate') {
      const run = data?.runs.find(run => run.id === payload.runId && run.media_id === activeId);
      const candidate = run?.candidates.find(item => item.candidate_id === payload.candidateId);
      if (!candidate || candidate.end_seconds - candidate.start_seconds < MIN_CLIP) return;
      if (at + candidate.end_seconds - candidate.start_seconds > sequenceLimit) { setError('片段放置后超过序列时长上限'); return; }
      clip = { id: crypto.randomUUID(), track, at, media_id: activeId, title: run?.request?.slice(0, 160) || '候选片段',
        start: candidate.start_seconds, end: candidate.end_seconds, run_id: payload.runId, candidate_id: payload.candidateId };
    }
    if (!clip) return;
    editTimeline(freezeTimeline(Math.max(sequenceTracks, track + 1), [...placedClips, clip]));
    selectSequenceClip(clip);
  }

  function trimDirectClip([start, end]: [number, number]) {
    if (!directSelection || end - start < MIN_CLIP - 1e-6 || directSelection.at + end - start > sequenceLimit) return;
    editTimeline(freezeTimeline(sequenceTracks, placedClips.map(clip => clip.id === directSelection.id ? { ...clip, start, end } : clip)));
  }

  const directAsset = directSelection && allMedia.find(item => item.id === directSelection.media_id);
  const transportPlaying = directSelection ? directPlaying : sequencePreview ? sequencePlaying : viewingOutput ? outputPlaying : playing;
  const transportPosition = directSelection ? previewSourceTime : sequencePreview ? sequenceCursor : viewingOutput ? outputPosition : position;
  const transportDuration = directSelection ? directAsset?.duration ?? 0 : sequencePreview ? previewDuration : viewingOutput ? output?.duration || 0 : media?.duration ? total : 0;
  const playable = Boolean(sequencePreview ? previewDuration : viewingOutput ? output : media);
  const transportSeek = (value: number) => directSelection ? setInspectedTime(value) : sequencePreview ? seekSequence(value) : viewingOutput ? seekOutput(value) : seek(value);
  const libraryTools = (kind: 'media' | 'history') => <>
    <label className="library-filter"><Search size={14}/><input type="search"
      aria-label={kind === 'history' ? '搜索历史' : '搜索素材'} placeholder={kind === 'history' ? '搜索历史' : '搜索素材'}
      value={libraryQuery} onChange={e => { setLibraryQuery(e.target.value); setLibraryPage(0); }}/></label>
    {libraryPages > 1 && <div className="library-pager" aria-label="素材与历史分页">
      <button type="button" aria-label="上一页" disabled={pageIndex === 0} onClick={() => setLibraryPage(pageIndex - 1)}>‹</button>
      <span>{pageIndex + 1} / {libraryPages}</span>
      <button type="button" aria-label="下一页" disabled={pageIndex + 1 === libraryPages} onClick={() => setLibraryPage(pageIndex + 1)}>›</button>
    </div>}
  </>;
  const menuAsset = assetMenu && allMedia.find(item => item.id === assetMenu.id);
  function assetMenuAt(item: Media, anchor: HTMLElement, x?: number, y?: number) {
    setAssetMenu({ id: item.id, ...menuAnchor(anchor, x, y) });
  }

  function closeAssetMenu(restoreFocus: boolean) {
    if (restoreFocus) assetMenu?.anchor.focus({ preventScroll: true });
    setAssetMenu(undefined);
  }

  function renderAssets() {
    const archived = libraryTab === 'archive';
    return <>{libraryTools('media')}
      <div className="asset-list">{libraryMedia.slice(libraryStart, libraryStart + LIBRARY_PAGE_SIZE).map((item, i) =>
        <div className="asset-row" key={item.id} onContextMenu={event => {
          event.preventDefault(); assetMenuAt(item, event.currentTarget.querySelector('button.asset-more') ?? event.currentTarget, event.clientX, event.clientY);
        }}>
          <button className={`asset ${activeId === item.id ? 'active' : ''}`} onClick={() => chooseMedia(item)} disabled={busy}
            draggable={multitrack && !archived} onDragStart={event => startStoryboardDrag(event, { kind: 'media', mediaId: item.id })}>
            <div className="asset-image"><img src={item.poster} alt={item.name} loading={i > 2 ? 'lazy' : 'eager'} draggable={false}/><span>{timecode(item.duration)}</span>{activeId === item.id && !multitrack && <i className="asset-check"><Check size={12}/></i>}</div>
            <div className="asset-info"><strong title={item.name}>{item.name}</strong>{item.favorite && <Star size={11} fill="currentColor" aria-label="已收藏"/>}</div>
            <div className="asset-meta">{item.width} × {item.height}<span>{item.fps.toFixed(0)} fps</span></div>
          </button>
          {!archived && multitrack && <IconButton label={`将 ${item.name} 加入序列`} className="asset-add"
            onClick={() => dropTimeline({ kind: 'media', mediaId: item.id }, nextTrack(placedClips), placedDuration)}><Plus size={13}/></IconButton>}
          <IconButton label={`${item.name} 的操作`} className="asset-more" aria-haspopup="menu" aria-expanded={assetMenu?.id === item.id}
            onClick={event => assetMenu?.id === item.id ? closeAssetMenu(true) : assetMenuAt(item, event.currentTarget)}><Ellipsis size={15}/></IconButton>
        </div>)}</div>
      {libraryMedia.length === 0 && (filter || archived) && <p className="empty-state">{filter ? '无匹配结果' : '暂无已移除素材'}</p>}
      {!archived && !filter && libraryMedia.length === 0 && <button className="import-tile lg" disabled={busy || !data} onClick={() => importDialog.current?.showModal()}><Plus size={22}/><span>导入素材</span></button>}
    </>;
  }

  useEffect(() => {
    if (!project || editor.openedAt === undefined) return;
    let through = handledView.current.get(project.id) ?? editor.openedAt;
    for (const event of editor.events) {
      if (event.seq <= through || event.seq > project.event_seq) continue;
      through = event.seq;
      if (event.type === 'catalog.changed') { void reconnect(true); continue; }
      if (event.type === 'candidates.ready' && !event.shot_id && event.payload?.retrieval_id &&
          event.payload.retrieval_id === project.last_query_run) {
        setCandidateBatchChoice({ scope: batchKey, id: event.payload.retrieval_id });
        setCandidatesOpen(true);
      }
      const view = event.type === 'workspace.view' ? event.payload?.view : undefined;
      if (!view) continue;
      if (view.open_media_id) {
        setOpenAssetRequest({ from: activeId, id: view.open_media_id });
        if (!allMedia.some(row => row.id === view.open_media_id)) void reconnect(true);
        continue;
      }
      const targetRun = view.history_run_id ?? view.candidate_run_id;
      if (targetRun) {
        setRunView({ mediaId: activeId, runId: targetRun, candidateId: view.candidate_id, shotId: view.shot_id });
        continue;
      }
      if (view.muted !== undefined) setMuted(view.muted);
      if (view.fit !== undefined) setFit(view.fit);
      if (view.glass !== undefined) setGlass(view.glass);
      if (view.palette !== undefined && flowPalettes[view.palette]) setPalette(view.palette);
      if (view.reviewed_only !== undefined) setOnlyReviewed(view.reviewed_only);
      if (view.candidates_open !== undefined) setCandidatesOpen(view.candidates_open);
      if (view.timeline_zoom !== undefined) setTimelineView({ seq: event.seq, value: view.timeline_zoom });
      if (view.board_zoom !== undefined || view.arrange_board) setBoardView({ seq: event.seq, zoom: view.board_zoom, arrange: view.arrange_board });
      if (view.board_nodes) layoutStoryboard(Object.fromEntries(view.board_nodes.map(node => [node.shot_id, { x: node.x, y: node.y }])));
      if (view.panel === 'media' || view.panel === 'history' || view.panel === 'archive') selectLibraryTab(view.panel);
      if (view.panel === 'candidates') setCandidatesOpen(true);
      if (view.panel === 'records' && !recordsDialog.current?.open) { recordsDialog.current?.showModal(); setRecordsOpen(true); }
      if (view.panel && view.panel !== 'records') {
        const id = view.panel === 'chat' ? 'edit-chat' : view.panel === 'candidates' ? 'drawer-candidates' : 'library-panel';
        requestAnimationFrame(() => document.getElementById(id)?.scrollIntoView({ block: 'nearest' }));
      }
      const selected = view.clip_ids?.filter(id => placedClips.some(clip => clip.id === id));
      const chosen = selected?.length === 1 ? placedClips.find(clip => clip.id === selected[0]) : undefined;
      const shot = view.shot_id ?? chosen?.shot_id;
      if (shot && draft.shots.some(item => item.id === shot)) {
        setStoryboardShotId(shot); setStoryboardCandidatePreview(null); setCandidateBatchChoice(undefined);
      }
      if (view.monitor === 'sequence' || (!view.monitor && selected)) {
        video.current?.pause(); outputVideo.current?.pause();
        setSequenceSelection(selected ?? []); setSequenceCursor(view.position ?? 0); setSequencePreview(true);
        setSequencePlaying(view.playing === true); setDirectPlaying(false); setFineTuneId(undefined); setInspectedTime(undefined);
      } else if (view.monitor === 'fine_tune' && chosen) {
        fineTuneClip(chosen);
        if (chosen.shot_id) setMonitorCommand({ mediaId: activeId, seq: event.seq, target: 'source', position: view.position ?? chosen.start, playing: view.playing });
        else { if (view.position !== undefined) setInspectedTime(view.position); if (view.playing !== undefined) setDirectPlaying(view.playing); }
      } else if (view.monitor === 'source' || view.monitor === 'delivery' || shot) {
        stopSequencePreview();
        setHistoryPreview(false); setShowSource(view.monitor !== 'delivery');
        const at = view.position ?? (shot ? draft.shots.find(item => item.id === shot)?.pick?.start : undefined);
        setMonitorCommand({ mediaId: activeId, seq: event.seq, target: view.monitor === 'delivery' ? 'delivery' : 'source', position: at, playing: view.playing });
      }
    }
    handledView.current.set(project.id, through);
    // Only apply newly committed commands; re-renders and manual edits must not replay them.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [editor.events, editor.openedAt, project?.id, project?.event_seq]);

  useEffect(() => {
    if (!openAssetRequest) return;
    if (openAssetRequest.from !== activeId) { setOpenAssetRequest(undefined); return; }
    const item = allMedia.find(row => row.id === openAssetRequest.id);
    if (item) { setOpenAssetRequest(undefined); chooseMedia(item, true); }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [openAssetRequest, activeId, allMedia]);

  useEffect(() => {
    if (!runView || runView.mediaId !== activeId) return;
    const candidateRecord = data?.runs.find(run => run.id === runView.runId && run.media_id === activeId);
    if (!candidateRecord) {
      const abort = new AbortController();
      void fetch(`/api/runs/${encodeURIComponent(runView.runId)}`, { signal: AbortSignal.any([abort.signal, AbortSignal.timeout(5000)]) })
        .then(async response => {
          if (!response.ok) throw new Error('无法读取该次检索');
          const result: Run = await response.json();
          if (result.id !== runView.runId || result.media_id !== activeId) throw new Error('检索记录已变化');
          if (!abort.signal.aborted) setData(old => old ? { ...old, runs: [result, ...old.runs.filter(item => item.id !== result.id)] } : old);
        }).catch(e => { if (!abort.signal.aborted) { setError((e as Error).message); setRunView(undefined); } });
      return () => abort.abort();
    }
    if (!runView.candidateId) { selectRun(candidateRecord, true); setRunView(undefined); return; }
    const candidate = candidateRecord.candidates.find(item => item.candidate_id === runView.candidateId);
    if (!candidate) { setError('候选片段已不存在'); setRunView(undefined); return; }
    if (runView.shotId && storyboardShot?.id !== runView.shotId && draft.shots.some(item => item.id === runView.shotId)) {
      setStoryboardShotId(runView.shotId); return;
    }
    if (runId !== candidateRecord.id) { setRunId(candidateRecord.id); return; }
    const range = restoreRange(activeId, candidateRecord.id, candidate);
    setCandidateBatchChoice({ scope: batchKey, id: candidateRecord.id });
    setStoryboardCandidatePreview({ scope: JSON.stringify([batchKey, candidateRecord.id]), candidateId: candidate.candidate_id, range });
    setCandidatesOpen(true); seekSource(range[0]); setRunView(undefined);
    // The run may arrive after the AG-UI notification; wait for the scoped candidate batch before seeking.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [runView, activeId, data?.runs, runId, storyboardShot?.id, batchKey]);

  useEffect(() => {
    if (!monitorCommand || monitorCommand.mediaId !== activeId || sequencePreview) return;
    const player = monitorCommand.target === 'delivery' ? outputVideo.current : video.current;
    if (!player) return;
    const apply = () => {
      const { position: at, playing: play } = monitorCommand;
      if (at !== undefined) player.currentTime = Math.min(at, player.duration);
      if (play === false) player.pause();
      if (play === true) void player.play().catch(() => setNotice('浏览器限制自动播放，请点击播放'));
      setMonitorCommand(current => current?.seq === monitorCommand.seq ? undefined : current);
    };
    if (player.readyState > 0) apply(); else player.addEventListener('loadedmetadata', apply, { once: true });
    return () => player.removeEventListener('loadedmetadata', apply);
  }, [monitorCommand, activeId, sequencePreview, viewingOutput]);

  useEffect(() => {
    if (editorVisible) return;
    video.current?.pause(); outputVideo.current?.pause();
    setSequencePlaying(false); setDirectPlaying(false);
    setAssetMenu(undefined); setCandidateMenu(undefined);
    if (docks.drawer) docks.close();
    // Minimize an inactive workbench without unmounting the working project.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [editorVisible]);

  return <div className={`studio ${route.view === 'home' ? 'studio-home' : ''} ${glass ? '' : 'glass-off'}`}>
    <div className={`flow-world ${route.view === 'home' ? 'studio-home-background' : 'is-paused studio-static-background'} palette-${palette}`} aria-hidden="true"><div className="flow-fallback"/></div>
    <a className="skip-link" href={editorVisible ? '#workspace' : route.view === 'home' ? '#project-home' : '#project-open-state'}>
      {editorVisible ? '跳到剪辑工作台' : route.view === 'home' ? '跳到项目首页' : '跳到项目状态'}
    </a>
    <ProjectHome active={route.view === 'home'} animate={animateHello} token={data?.token} offline={connection === 'reconnecting'}
      media={allMedia} collaborative={collaborative} request={editor.request}
      onOpen={summary => navigate({ view: 'editor', mediaId: summary.media_id, projectId: summary.id })}
      onCreate={async (id, name, goal) => enterProject(await editor.create(id, name, goal))}
      onRetry={() => void reconnect()} onEditor={() => navigate(lastEditor.current, false, visitedEditor)}
      onImport={() => importDialog.current?.showModal()}/>
    {route.view === 'editor' && !editorVisible && <main id="project-open-state" className="project-open-state" aria-label="打开剪辑项目">
      <div role={routeError || connection === 'reconnecting' ? 'alert' : 'status'}>
        {routeError || (connection === 'reconnecting' ? '本地服务未连接，暂时无法打开项目' : '正在打开剪辑项目…')}
      </div>
      <button type="button" className="lg" onClick={() => navigate({ view: 'home' })}>返回项目首页</button>
      {(routeError || connection === 'reconnecting') && <button type="button" className="lg" onClick={() => {
        setRouteError(''); setRouteAttempt(n => n+1); void reconnect();
      }}>重试</button>}
    </main>}
    {visitedEditor && <div className="app-body" hidden={!editorVisible}>
      <header className="topbar">
        <div className="workspace-navigation">
          <a className="wordmark" href="/" aria-label="返回项目首页" title="项目首页" onClick={event => {
            if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
            event.preventDefault(); navigate({ view: 'home' });
          }}>cutliner<span className="wordmark-dot"/></a>
          <IconButton quiet label="导入素材" disabled={busy || !data} onClick={() => importDialog.current?.showModal()}><Plus size={17}/></IconButton>
        </div>
        <div className="workspace-title" title={media?.name}>{project ? <ProjectMenu key={project.id}
          project={project} request={editor.request} report={setError}
          archiveJump={archiveJump?.project === project.id ? archiveJump.ids : undefined}
          onArchiveOpened={() => setArchiveJump(undefined)}
          onSwitch={async id => enterProject(await editor.switchTo(activeId, id))}
          onCreate={async (name, goal) => enterProject(await editor.create(activeId, name, goal))}
          onBrief={(name, goal) => editor.action(activeId, 'brief', { name, goal })}/>
          : media?.name || '剪辑工作台'}</div>
        <div className="top-actions">
          <span className={`local-status ${connection !== 'connected' ? 'disconnected' : ''}`} title={connection === 'connected' ? '本地已连接' : '本地服务未连接'} aria-label={connection === 'connected' ? '本地已连接' : '本地服务未连接'} role="img"><i/></span>
          {docks.compact && <IconButton quiet label="素材面板" aria-controls="library-panel" aria-expanded={docks.drawer === 'library'}
            onClick={event => docks.open('library', event.currentTarget)}><LibraryBig size={17}/></IconButton>}
          <IconButton quiet label={docks.compact ? '候选与剪辑对话' : '定位剪辑对话'}
            aria-controls={docks.compact ? 'editing-workbench' : 'edit-chat'}
            aria-expanded={docks.compact ? docks.drawer === 'chat' : undefined} onClick={event => {
            if (docks.compact) { docks.open('chat', event.currentTarget); return; }
            const input = document.getElementById('edit-instruction');
            if (input instanceof HTMLTextAreaElement && !input.disabled) input.focus();
            else document.getElementById('edit-chat')?.scrollIntoView({ block: 'nearest' });
          }}><MessageSquare size={16}/></IconButton>
          <IconButton quiet label="工作台设置" onClick={() => settingsDialog.current?.showModal()}><Settings2 size={17}/></IconButton>
          {output && <a className="export-button cl-control cl-secondary" aria-label="下载成片" title="下载成片" href={output.url} download={output.filename}><span className="export-label">下载成片</span><ArrowDownToLine size={15}/></a>}
        </div>
      </header>

      <div className="task-control-bar" aria-label="任务控制">
        <div className="task-status" role="status">
          {connection !== 'connected' ? <WifiOff size={13}/> : (jobActive && contextJob) || projectRunning ? <LoaderCircle size={13} className="spin"/> : <Workflow size={13}/>}
          <span title={contextJob?.stage}>{connection === 'reconnecting' ? '正在重新连接' : connection === 'connecting' ? '正在连接' : project?.run?.message || (jobActive && contextJob ? contextJob.stage : boardOutput ? '成片已导出' : '就绪')}</span>
        </div>
        <div className="task-control-actions">
          {connection === 'reconnecting' && <button className="lg" onClick={() => void reconnect()}>重连</button>}
          {jobActive && contextJob && <button className="lg job-stop" disabled={stopping || contextJob.status === 'cancelling' || connection !== 'connected'} title="停止后续工作；已发送的 API 请求可能仍计费" onClick={() => void stopJob()}><Square size={12}/>{stopping || contextJob.status === 'cancelling' ? '正在停止' : '停止任务'}</button>}
          {contextJob?.can_retry && !busy && <button className="lg" disabled={connection !== 'connected'} onClick={() => { setRetryConsent(false); retryDialog.current?.showModal(); }}><RotateCcw size={13}/>重试任务</button>}
          <button className="lg records-trigger" aria-haspopup="dialog" aria-controls="agent-records" onClick={() => { recordsDialog.current?.showModal(); setRecordsOpen(true); }}><Workflow size={13}/>执行记录</button>
        </div>
      </div>

      <main id="workspace" className={`workspace storyboard-workspace${libraryRail ? ' library-collapsed' : ''}`}>
        <StoryboardBoard key={workspaceId} draft={draft} mediaId={activeId} selected={storyboardShot}
          disabled={!data || (collaborative ? !project : busy)} onSelect={selectStoryboardShot}
          onLayout={layoutStoryboard} onConnect={(from, to) => editStoryboard(shots => connectShots(shots, from, to))}
          onDrop={dropOnStoryboard} viewCommand={boardView}/>
        <section className="viewer-zone" aria-label="视频预览">
          <div className="viewer-header">
            <div className="viewer-name">
              <div className="viewer-tabs" role="group" aria-label="预览来源">
                <button aria-pressed={!viewingOutput && !sequencePreview} onClick={() => { stopSequencePreview(); setShowSource(true); }}>原片</button>
                {placedDuration > 0 && <button aria-pressed={sequencePreview} onClick={() => seekSequence(sequenceCursor)}>序列</button>}
                {boardOutput && <button aria-pressed={viewingOutput && isBoardOutput} onClick={() => { stopSequencePreview(); setHistoryPreview(false); setShowSource(false); }}>编排成片</button>}
                {singleOutput && <button aria-pressed={viewingOutput && !isBoardOutput} onClick={() => { stopSequencePreview(); setHistoryPreview(true); setShowSource(false); }}>历史成片</button>}
              </div>
              <span className="viewer-file" title={sequencePreview || directSelection ? previewAsset?.filename : viewingOutput ? output?.filename : media?.filename}>{sequencePreview || directSelection ? previewAsset?.filename : viewingOutput ? output?.filename : media?.filename}</span>
              {viewingOutput && !isBoardOutput && delivery?.reviewed && <span className="verified-stamp"><ShieldCheck size={12}/>已复核</span>}
            </div>
            <div className="viewer-mode">
              {media && !viewingOutput && !sequencePreview && !directSelection && <button className="cl-control" onClick={openRangePreview}>选段预览</button>}
              <button className="cl-control" onClick={() => setFit(!fit)} aria-label="填充画面" aria-pressed={!fit}>{fit ? '适应' : '填充'}</button>
            </div>
          </div>
          <div className="preview-stage" ref={stage}>
            {sequencePreview || directSelection ? [underCursor, upcomingClip].filter((clip): clip is VisibleClip => Boolean(clip)).map(clip => {
              const front = clip.id === underCursor?.id;
              return <div className={`sequence-monitor-slot ${front ? '' : 'is-preload'}`} key={clip.id} aria-hidden={!front}>
                <SequenceMonitor media={front ? previewAsset : upcomingAsset} sourceTime={front ? previewSourceTime : clip.start}
                  playing={front && (directSelection ? directPlaying : sequencePlaying)} muted={!front || muted} fit={fit}
                  onToggle={directSelection ? () => setDirectPlaying(value => !value) : toggleSequence}
                  onReady={ready => setClipReady(clip.id, ready)}
                  onUnavailable={front ? reason => { setSequencePlaying(false); setDirectPlaying(false); setError(reason); } : undefined}
                  onSourceTime={directSelection ? setInspectedTime : undefined} onSourceEnded={directSelection ? () => setDirectPlaying(false) : undefined}/>
              </div>;
            }).concat(underCursor ? [] : [<div className="sequence-monitor-gap" key="gap" aria-label="序列空白画面"/>]) : viewingOutput && output ?
              <video ref={outputVideo} key={`output-${output.id}`} src={output.url} muted={muted} playsInline preload="metadata" style={{ objectFit: fit ? 'contain' : 'cover' }}
                onLoadedMetadata={e => { e.currentTarget.playbackRate = speed; }} onTimeUpdate={e => setOutputPosition(e.currentTarget.currentTime)}
                onPlay={() => setOutputPlaying(true)} onPause={() => setOutputPlaying(false)} onEnded={() => setOutputPlaying(false)} onClick={() => void togglePlay()}
                onError={() => {
                  if (isBoardOutput) {
                    setBoard(activeId, current => ({ ...current, output: undefined }));
                    setShowSource(true);
                    setError('分镜成片文件不可用，请重新导出。');
                  } else {
                    setError('成片不可用，请重新选择版本。');
                    setShowSource(true);
                  }
                }}/> :
              media && unsupportedMedia === media.id ? <img className="range-preview-poster" src={still?.id === media.id ? `/api/thumb/${media.id}?t=${still.at.toFixed(2)}` : media.poster} alt={media.name} style={{ objectFit: fit ? 'contain' : 'cover' }}
                onError={event => { if (event.currentTarget.getAttribute('src') !== media.poster) event.currentTarget.src = media.poster; }}/> :
              media ? <video ref={video} key={`source-${media.id}`} src={media.url} poster={media.poster} muted={muted} playsInline preload="metadata" style={{ objectFit: fit ? 'contain' : 'cover' }}
                onLoadedMetadata={e => { const player = e.currentTarget; if (Number.isFinite(player.duration) && player.duration > 0) setLoadedDuration({ id: media.id, seconds: player.duration }); player.currentTime = Math.min(position, media.duration); player.playbackRate = speed; }}
                onTimeUpdate={e => { const player = e.currentTarget; setPosition(player.currentTime); if (player.currentTime >= sourcePlaybackEnd && !player.paused) { player.pause(); player.currentTime = sourcePlaybackStart; } }}
                onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onEnded={() => setPlaying(false)} onError={() => setUnsupportedMedia(media.id)} onClick={() => void togglePlay()}/> :
              <div className="preview-empty"><Clapperboard size={40}/><button onClick={() => importDialog.current?.showModal()} disabled={!data}>导入视频 <Plus size={16}/></button></div>}
          </div>
          <div className="transport" aria-label="播放控制">
            <div className="transport-buttons">
              <IconButton quiet label={sequencePreview || viewingOutput ? '跳到成片开头' : '跳到选段开头'} onClick={() => transportSeek(sequencePreview || viewingOutput ? 0 : sourceRange[0])} disabled={!playable}><SkipBack size={16}/></IconButton>
              <IconButton quiet label={transportPlaying ? '暂停' : '播放'} aria-pressed={transportPlaying} className="play-button cl-secondary" onClick={() => directSelection ? setDirectPlaying(value => !value) : sequencePreview ? toggleSequence() : !viewingOutput && media?.id === unsupportedMedia ? openRangePreview() : void togglePlay()} disabled={!playable}>{transportPlaying ? <Pause size={17} fill="currentColor"/> : <Play size={17} fill="currentColor"/>}</IconButton>
              <IconButton quiet label={sequencePreview || viewingOutput ? '跳到成片结尾' : '跳到选段结尾'} onClick={() => transportSeek(sequencePreview || viewingOutput ? transportDuration : sourceRange[1])} disabled={!playable}><SkipForward size={16}/></IconButton>
            </div>
            <input className="transport-progress" type="range" min={0} max={transportDuration || 1} step="0.01" value={Math.min(transportPosition, transportDuration)} disabled={!playable} aria-label={sequencePreview ? '序列播放进度' : viewingOutput ? '成片播放进度' : '原片播放进度'} aria-valuetext={timecode(transportPosition, true)} onChange={e => transportSeek(e.currentTarget.valueAsNumber)}/>
            <span className="transport-time">{timecode(transportPosition, true)}<small> / {timecode(transportDuration, true)}</small></span>
            <div className="transport-buttons">
              <IconButton quiet label={muted ? '打开声音' : '静音'} aria-pressed={!muted} disabled={!playable} onClick={() => setMuted(!muted)}>{muted ? <VolumeX size={16}/> : <Volume2 size={16}/>}</IconButton>
              <IconButton quiet label="全屏预览" disabled={!playable} onClick={() => { void stage.current?.requestFullscreen().catch(() => setNotice('当前窗口不支持全屏')); }}><Expand size={16}/></IconButton>
            </div>
          </div>
        </section>
        <section className="sequence-workbench" aria-label="成片时间线">
          <VideoTimeline key={workspaceId} clips={placedClips} tracks={sequenceTracks} duration={placedDuration} cursor={timelineCursor} zoomCommand={timelineView}
            selectedIds={selectionIds} previewDuration={previewDuration} playing={sequencePlaying} editable={multitrack} limit={sequenceLimit}
            onPlay={toggleSequence} onSeek={seekTimeline} onSelect={selectSequenceClip} onFineTune={fineTuneClip} onChange={editTimeline} onDrop={dropTimeline}
            sourceDuration={id => allMedia.find(item => item.id === id)?.duration ?? 0}/>
          <CutRuler key={`${activeId}/${directSelection?.id ?? storyboardShot?.id ?? ''}/${boardPreview?.candidateId ?? ''}`}
            range={directSelection ? [directSelection.start, directSelection.end] : cutRange} anchorPosition={rulerAnchor}
            mediaId={directAsset?.id ?? media?.id} showFrames={!sequencePreview}
            duration={directSelection ? directAsset?.duration ?? 0 : media ? total : 0} fps={directAsset?.fps ?? media?.fps ?? 25}
            position={directSelection ? inspectedTime ?? directSelection.start : position}
            label={directSelection?.title ?? (boardPreview ? '候选预览' : storyboardShot?.title)}
            disabled={sequencePreview || !media || (collaborative ? !project : busy)} locked={!directSelection && storyboardShot?.locked}
            onSeek={at => { if (directSelection) { setDirectPlaying(false); setInspectedTime(at); } else seekSource(at, false, true); }}
            onNavigate={at => { if (directSelection) { setDirectPlaying(false); setInspectedTime(at); } else seekSource(at, true, true); }}
            onChange={directSelection ? trimDirectClip : applyCutRange}
            onUnlock={() => storyboardShot && editStoryboard(shots => shots.map(shot => shot.id === storyboardShot.id ? { ...shot, locked: false } : shot))}/>
        </section>

        {docks.compact && docks.drawer && <div className="workbench-drawer-backdrop" aria-hidden="true" onClick={docks.close}/>}
        <aside id="library-panel" className={`library${libraryRail ? ' library-icon-rail' : ''}`} aria-label="素材与历史"
          hidden={docks.compact && docks.drawer !== 'library'} role={docks.compact ? 'dialog' : undefined}
          aria-modal={docks.compact && docks.drawer === 'library' ? true : undefined}>
          <div className="library-dock-bar">
            {docks.compact ? <><span>素材面板</span><IconButton label="关闭素材面板" data-dock-close onClick={docks.close}><X size={17}/></IconButton></>
              : <IconButton label={libraryRail ? '展开素材面板' : '收起素材面板'} aria-controls="library-content"
                  aria-expanded={!libraryRail} onClick={() => docks.setDesktopCollapsed(!libraryRail)}>
                  {libraryRail ? <PanelLeftOpen size={17}/> : <PanelLeftClose size={17}/>}</IconButton>}
          </div>
          <div className="library-tabs" role="tablist" aria-label="素材面板"
            aria-orientation={libraryRail ? 'vertical' : 'horizontal'}
            onKeyDown={event => {
              const index = visibleLibraryTabs.findIndex(([key]) => key === libraryTab);
              const count = visibleLibraryTabs.length;
              const nextIndex = event.key === 'Home' ? 0 : event.key === 'End' ? count - 1
                : event.key === 'ArrowLeft' || (libraryRail && event.key === 'ArrowUp') ? (index + count - 1) % count
                  : event.key === 'ArrowRight' || (libraryRail && event.key === 'ArrowDown') ? (index + 1) % count : -1;
              if (nextIndex < 0) return;
              event.preventDefault(); event.stopPropagation();
              const next = visibleLibraryTabs[nextIndex][0];
              selectLibraryTab(next);
              document.getElementById(`library-tab-${next}`)?.focus();
            }}>
            {visibleLibraryTabs.map(([key, label, Icon]) => <button key={key} id={`library-tab-${key}`} type="button" role="tab" aria-label={label} title={label}
              aria-controls={`library-${key}`} aria-selected={libraryTab === key} tabIndex={libraryTab === key ? 0 : -1}
              onClick={() => { selectLibraryTab(key); if (libraryRail) docks.setDesktopCollapsed(false); }}><Icon size={15} aria-hidden="true"/><span>{label}</span>
              {key === 'media' && <small aria-hidden="true">{data?.media.length ?? 0}</small>}
            </button>)}
          </div>
          <div id="library-content" className="library-content" hidden={libraryRail}>
          <div id="library-media" className="library-pane" role="tabpanel" aria-labelledby="library-tab-media" hidden={libraryTab !== 'media'}>
            {libraryTab === 'media' && renderAssets()}
          </div>
          <div id="library-people" className="library-pane" role="tabpanel" aria-labelledby="library-tab-people" hidden={libraryTab !== 'people'}>
            {libraryTab === 'people' && (media
              ? <PeoplePanel key={media.id} mediaId={media.id} token={data?.token ?? ''} preview={openSourcePreview}
                  locate={at => { seekSource(at); if (docks.compact) docks.close(); }}/>
              : <p className="empty-state">请先在素材库选中一部影片。</p>)}
          </div>
          {visibleLibraryTabs.some(([key]) => key === 'archive') && <div id="library-archive" className="library-pane" role="tabpanel" aria-labelledby="library-tab-archive" hidden={libraryTab !== 'archive'}>
            {libraryTab === 'archive' && renderAssets()}
          </div>}
          <div id="library-history" className="library-pane" role="tabpanel" aria-labelledby="library-tab-history" hidden={libraryTab !== 'history'}>
            {libraryTab === 'history' && <>{libraryTools('history')}
              <div className="history-list">{libraryRuns.slice(libraryStart, libraryStart + LIBRARY_PAGE_SIZE).map(r => <button className={`history-item ${r.id === runId ? 'active' : ''}`} key={r.id} onClick={() => { if (!busy) { setJob(null); selectRun(r, true); } }} disabled={busy}><span>{r.created}<ArrowUpRight size={14}/></span><strong>{r.request || r.task.query}</strong><small>{historyLabel(r)}</small></button>)}{libraryRuns.length === 0 && <p className="empty-state">{filter ? '无匹配结果' : '暂无记录'}</p>}</div>
            </>}
          </div>
          </div>
        </aside>
        <aside id="editing-workbench" className={`editing-workbench ${candidatesOpen ? '' : 'candidates-collapsed'}`} aria-label="候选与剪辑对话"
          hidden={docks.compact && docks.drawer !== 'chat'} role={docks.compact ? 'dialog' : undefined}
          aria-modal={docks.compact && docks.drawer === 'chat' ? true : undefined}>
          {docks.compact && <div className="editing-drawer-bar library-dock-bar"><span>候选与剪辑对话</span>
            <IconButton label="关闭剪辑对话" data-dock-close onClick={docks.close}><X size={17}/></IconButton></div>}
          <section className="candidate-dock" aria-labelledby="candidate-dock-title">
            <h2 id="candidate-dock-title"><button type="button" className="dock-disclosure" aria-expanded={candidatesOpen}
              aria-controls="drawer-candidates" onClick={() => setCandidatesOpen(open => !open)}>
              <Film size={15}/>候选片段<small>{visibleCandidates.length}</small><ChevronDown size={14}/>
            </button></h2>
          <div id="drawer-candidates" className="candidate-section" hidden={!candidatesOpen}>
            <div className="candidate-heading candidate-tools">
              <p className="storyboard-candidate-query" title={candidateRun?.request}>{candidateRun?.request || storyboardShot?.target}</p>
              {candidateRun?.transcript && <a className="icon-button cl-control cl-icon" href={`/api/transcripts/${candidateRun.id}/srt`} download="cutliner.srt" title="下载字幕 SRT" aria-label="下载字幕 SRT"><Captions size={16}/></a>}
              <IconButton quiet label={onlyReviewed ? '显示全部候选' : '仅显示已审核'} aria-pressed={onlyReviewed} onClick={() => setOnlyReviewed(!onlyReviewed)}><SlidersHorizontal size={16}/></IconButton>
            </div>
            {(candidateBatches.length > 1 || (candidateBatches.length > 0 && !defaultBatch)) && <div className="storyboard-candidate-source">
              <GlassField><select aria-label="候选批次"
                value={candidateBatchId} onChange={event => {
                  setStoryboardCandidatePreview(null);
                  setCandidateBatchChoice({ scope: batchKey, id: event.target.value });
                }}>
                {!defaultBatch && <option value="">镜头候选</option>}
                {candidateBatches.map(batch => <option value={batch.id} key={batch.id}>{batch.label}</option>)}
              </select></GlassField>
            </div>}
            <div className="candidates" id="candidate-list">{visibleCandidates.map((c,i) => {
              const assigned = isBoardPick(c.candidate_id);
              const start = assigned && boardPick ? boardPick.start : c.start_seconds;
              const end = assigned && boardPick ? boardPick.end : c.end_seconds;
              const verdict = poolVerdict(c);
              const verified = isVerified(verdict);
              return <div className="candidate-row" key={`${candidateBatchId}/${c.candidate_id}`}>
              <button className={`candidate ${selectedPoolCandidate === c.candidate_id ? 'active' : ''}`} aria-pressed={selectedPoolCandidate === c.candidate_id}
                onClick={() => chooseCandidate(c)} disabled={busy && !project}
                aria-haspopup="menu" aria-expanded={menuCandidate?.candidate_id === c.candidate_id}
                onContextMenu={event => {
                  event.preventDefault();
                  setCandidateMenu({ ...menuAnchor(event.currentTarget, event.clientX, event.clientY), id: c.candidate_id, batch: candidateBatchId });
                }}
                onKeyDown={event => {
                  if (!opensMenu(event)) return;
                  event.preventDefault(); event.stopPropagation();
                  setCandidateMenu({ ...menuAnchor(event.currentTarget), id: c.candidate_id, batch: candidateBatchId });
                }}
                draggable={!busy || Boolean(project)} onDragStart={event => startStoryboardDrag(event, { kind: 'candidate', runId: candidateBatchId, candidateId: c.candidate_id })}>
                <div className="candidate-image"><img draggable={false} loading="lazy" decoding="async" src={`/api/thumb/${activeId}?t=${(start + end) / 2}`} alt={`候选片段 ${i+1} 的中间画面`}/><span>{String(i+1).padStart(2,'0')}</span></div>
                <div className="candidate-body"><strong>{timecode(start, true)}<span>—</span>{timecode(end, true)}</strong><p title={c.evidence_source === 'dialogue' ? c.model_evidence[0]?.label : undefined}>{c.model_evidence.map(e => e.modality === 'dialogue' ? e.label : data?.events.find(v => v.value === e.label)?.label || (e.modality === 'visual' ? '视觉匹配' : e.label)).filter((v,j,a) => a.indexOf(v) === j).join(' · ')}</p><div>{assigned && <span className="verdict pass">当前选片</span>}<span className={verified ? 'verdict pass' : 'verdict'}>{verified ? '已审核' : verdict === 'reject' ? '未通过' : '待审核'}</span><span className="model-score">{(end - start).toFixed(1)} 秒</span></div></div>
              </button>
              <IconButton label={`将候选 ${i + 1} 加入分镜`} disabled={busy && !project} onClick={() => assignStoryboardPick(candidateBatchId, c.candidate_id, storyboardShot && !storyboardShot.pick ? { assignId: storyboardShot.id } : {})}><Plus size={16}/></IconButton>
            </div>; })}
              {!visibleCandidates.length && <div className="candidate-empty"><ScanLine size={22}/><strong>{
                scopedBoard && candidateBatchId && !candidateRun ? unavailableBatch === candidateBatchId ? '候选记录不可用' : '正在读取候选…'
                  : onlyReviewed ? '暂无已审核片段' : '暂无候选'}</strong></div>}
            </div>
          </div>
          </section>
          <StoryboardPanel key={workspaceId} draft={draft} mediaId={activeId} mediaName={project?.name || media?.name}
            selected={draft.shots.find(shot => shot.id === storyboardShotId)}
            selectedClips={sequenceSelected} sequenceDuration={placedDuration}
            turns={chatTurns} events={editor.events} disabled={!data || (collaborative ? !project : busy)} onInstruction={sendInstruction}
            onOpenArchives={project ? ids => setArchiveJump({ project: project.id, ids }) : undefined}
            onLoadEarlier={conversation.loadOlder} seed={composerSeed?.project === workspaceId ? composerSeed : undefined}
            onNewProject={project ? async (goal, original) => {
              try {
                const created = await editor.create(activeId, goal.replace(/^(?:请)?(?:新建|另建|另开|新开)(?:一个)?(?:剪辑)?项目[：:\s]*/u, '').slice(0, 36) || '新剪辑', goal);
                const rest = original.replace(/^(?:请)?(?:新建|另建|另开|新开)(?:一个)?(?:剪辑)?项目[：:\s]*/u, '');
                enterProject(created);
                setComposerSeed({ project: created.id, value: rest === original ? original : '生成初剪：' + goal });
              } catch (e) { setError((e as Error).message); }
            } : undefined}
            onExport={exportStoryboard} onPreview={() => { stopSequencePreview(); setHistoryPreview(false); setShowSource(false); }}
            collaboration={project && {
              running: projectRunning, status: project.run?.status || '', message: latestProgress || project.run?.message || '',
              runId: project.run?.id, issue: editor.saving ? undefined : project.issues[0], saving: editor.saving,
              transport: data?.features?.ag_ui ? editor.transport : undefined,
              onStop: () => { if (project.run) void projectAction('control', { action: 'cancel', run_id: project.run.id }); },
            }}/>
        </aside>
      </main>
    </div>}

    {candidateMenu && menuCandidate && <ContextMenu x={candidateMenu.x} y={candidateMenu.y} id="candidate-action-menu" label="候选片段操作"
      onClose={restore => { if (restore && candidateMenu.anchor.isConnected) candidateMenu.anchor.focus({ preventScroll: true }); setCandidateMenu(undefined); }}
      actions={[
        { label: '查看候选', icon: <Play size={14}/>, run: () => chooseCandidate(menuCandidate) },
        { label: '加入分镜', icon: <Plus size={14}/>,
          unavailable: draft.shots.length >= MAX_SHOTS && !(storyboardShot && !storyboardShot.pick && !storyboardShot.locked) ? '分镜已达上限' : undefined,
          run: () => {
            const target = storyboardShot && !storyboardShot.pick && !storyboardShot.locked ? storyboardShot : undefined;
            assignStoryboardPick(candidateMenu.batch, menuCandidate.candidate_id, target ? { assignId: target.id } : {});
          } },
        { label: '加入序列', icon: <Clapperboard size={14}/>,
          unavailable: !multitrack ? '项目未启用多轨编辑' : placedClips.length >= MAX_VIDEO_CLIPS ? '序列片段已达上限'
            : placedDuration + menuCandidate.end_seconds - menuCandidate.start_seconds > sequenceLimit ? '序列剩余时长不足' : undefined,
          run: () => dropTimeline({ kind: 'candidate', runId: candidateMenu.batch, candidateId: menuCandidate.candidate_id },
            nextTrack(placedClips), placedDuration) },
      ]}/>}
    {assetMenu && menuAsset && <ContextMenu x={assetMenu.x} y={assetMenu.y} onClose={closeAssetMenu} actions={menuAsset.library_hidden
      ? [{ label: '恢复到素材库', icon: <RotateCcw size={14}/>, run: () => void updateAsset(menuAsset, { hidden: false }) }]
      : [
        { label: '重命名', icon: <Pencil size={14}/>, run: () => { setRenaming({ item: menuAsset, value: menuAsset.name }); renameDialog.current?.showModal(); } },
        { label: menuAsset.favorite ? '取消收藏' : '收藏素材', icon: <Star size={14}/>, run: () => void toggleFavorite(menuAsset) },
        ...(multitrack ? [{ label: '加入序列', icon: <Plus size={14}/>, run: () => dropTimeline({ kind: 'media', mediaId: menuAsset.id }, nextTrack(placedClips), placedDuration) }] : []),
        { label: '从素材库移除', icon: <Trash2 size={14}/>, danger: true, run: () => {
          if (window.confirm(`将「${menuAsset.name}」移出素材库？原视频和已用片段会保留。`)) void updateAsset(menuAsset, { hidden: true });
        } },
      ]}/>}

    {error && <div className="error-toast" role="alert"><div><strong>需要注意</strong><p>{error}</p></div><IconButton label="关闭错误提示" onClick={() => setError('')}><X size={18}/></IconButton></div>}
    {notice && <div className="notice-toast" role="status"><Check size={17}/><span>{notice}</span><IconButton label="关闭通知" onClick={() => setNotice('')}><X size={15}/></IconButton></div>}

    {modal(importDialog,'导入素材',<><input ref={fileInput} type="file" accept="video/*,.mkv" hidden onChange={e => { const file = e.target.files?.[0]; if(file) void importMedia(file); e.target.value=''; }}/><button className="file-drop" onClick={() => fileInput.current?.click()} disabled={importing} onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); if(e.dataTransfer.files[0]) void importMedia(e.dataTransfer.files[0]); }}><Plus size={28}/><strong>{importing ? '正在导入…' : '选择或拖入视频'}</strong><span>最大 4 GB</span></button><div className="or-divider">或通过本地路径导入</div><form onSubmit={e => { e.preventDefault(); void importMedia(); }}><label className="field-label">文件路径<input value={importPath} onChange={e => setImportPath(e.target.value)} placeholder="D:\Videos\my-video.mp4" required/></label><button className="cl-control cl-primary" aria-busy={importing} disabled={!importPath.trim() || importing} type="submit">导入 <ArrowRight size={17}/></button></form></>)}
    {modal(renameDialog, '重命名素材', renaming && <form onSubmit={async event => {
      event.preventDefault();
      if (renaming.value.trim() && await updateAsset(renaming.item, { name: renaming.value.trim() })) renameDialog.current?.close();
    }}><label className="field-label">素材名称<input autoFocus maxLength={160} value={renaming.value} required
      onChange={event => setRenaming({ ...renaming, value: event.target.value })}/></label>
      <button type="submit" className="primary lg" disabled={!renaming.value.trim() || savingFavorite !== null}>保存</button>
    </form>, () => setRenaming(undefined))}
    {modal(previewDialog,previewRange ? `${timecode(previewRange.start, true)} — ${timecode(previewRange.end, true)}` : '选段预览',previewRange && (
      previewError ? <div className="preview-failure" role="alert"><p>{previewError}</p>
        <button type="button" className="primary lg" onClick={() => { setPreviewError(''); setPreviewAttempt(value => value + 1); }}>重试预览</button>
      </div> : <video key={`${previewRange.url}/${previewAttempt}`} className="range-preview-video" src={previewRange.url}
        playsInline autoPlay muted controls onError={event => setPreviewError(mediaFailure(event.currentTarget))}/>
    ),() => { setPreviewRange(null); setPreviewError(''); })}
    {modal(settingsDialog,'设置',<>
      <div className="setting-row"><strong>液态玻璃</strong><button className="switch" role="switch" aria-checked={glass} aria-label="完整液态玻璃" onClick={() => setGlass(!glass)}><span/></button></div>
      <div className="setting-row"><strong>背景配色</strong><button className="background-palette lg" aria-label={`切换背景配色，当前为${flowPalettes[palette].name}`} onClick={() => setPalette((palette + 1) % flowPalettes.length)}><span className={`palette-swatch palette-${palette}`}/><span>{flowPalettes[palette].name}</span></button></div>
      <div className="setting-row"><strong>快捷键</strong><IconButton label="查看快捷键" onClick={() => { settingsDialog.current?.close(); helpDialog.current?.showModal(); }}><CircleHelp size={18}/></IconButton></div>
    </>)}
    {modal(helpDialog,'快捷键',<div className="shortcut-list">{[['Space','播放 / 暂停'],['← / →','前后移动一秒'],['手柄 + ← / →','入点 / 出点移动一帧'],['手柄 + Shift + ← / →','入点 / 出点移动十帧'],['Tab','在控件之间导航'],['Esc','关闭当前窗口']].map(([key,text]) => <div key={key}><span>{text}</span><kbd>{key}</kbd></div>)}</div>)}
    {modal(retryDialog,'重试原任务',<><div className="auto-confirm"><RotateCcw size={25}/><div><strong>{job?.scope?.media_name}</strong><p>{job?.scope?.query || job?.request}</p>{job?.scope?.ranges?.map(range => <p key={range.candidate_id}>{timecode(range.start, true)} — {timecode(range.end, true)}</p>)}</div></div><p className="dialog-description">按原任务与原范围重新执行，保留已有记录。</p>{job?.requires_cloud && <label className="check-line auto-authorization"><input type="checkbox" checked={retryConsent} onChange={e => setRetryConsent(e.target.checked)}/>重新授权本次云端调用，可能产生 API 费用</label>}<button className="primary lg" disabled={busy || !job?.can_retry || job.requires_cloud && !retryConsent} onClick={() => void retryJob()}><RotateCcw size={16}/>确认重试</button></>)}
    <dialog id="agent-records" className="records-dialog" ref={recordsDialog} aria-labelledby="records-title" onClose={() => setRecordsOpen(false)} onClick={e => { if (e.target === e.currentTarget) e.currentTarget.close(); }}>
      <div className="dialog-head"><h2 id="records-title">Agent 执行记录</h2><IconButton label="关闭执行记录" onClick={() => recordsDialog.current?.close()}><X size={19}/></IconButton></div>
      {recordsOpen && <>
        {project && <StoryboardActivity events={projectEvents} shots={draft.shots}/>}
        {currentRun?.deliveries?.length ? <details className="records-composition records-versions">
          <summary className="lg"><History size={15}/>历史成片<ChevronDown size={13}/></summary>
          <ArtifactVersions run={currentRun} selectedId={artifactId} candidate={currentRun.candidates.find(c => c.candidate_id === selectedPoolCandidate)}
            trim={sourceRange} disabled={busy || loadingArtifact} onSelect={id => void chooseArtifact(id).then(() => recordsDialog.current?.close())} onApply={applyArtifactRange}/>
        </details> : null}
        {(!project || currentRun) && <AgentConsole job={contextJob} run={currentRun} delivery={delivery}/>}
      </>}
    </dialog>
  </div>;
}
