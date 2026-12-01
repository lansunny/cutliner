import { useCallback, useRef, useState } from 'react';
import type { DragEvent } from 'react';
import type { Media, StoryboardShot } from './studio-types';
import type { EditTimeline } from './video-timeline-state';

export const MAX_SHOTS = 12;
export const MAX_ASSEMBLY_SECONDS = 1200;
export const BOARD_START = '@start';
export const BOARD_END = '@end';
export type BoardPoint = { x: number; y: number };
export type BoardPositions = Record<string, BoardPoint>;
export type StoryboardDraft = {
  revision: string;
  shots: StoryboardShot[];
  prompt: string;
  planJob?: string;
  sequence?: EditTimeline | null;
  max_seconds?: number | null;
  positions?: BoardPositions;
  output?: { revision: string; media: Media };
};

const emptyDraft: StoryboardDraft = { revision: '', shots: [], prompt: '' };
const storageKey = (media: string) => `cutliner:storyboard:v1:${media}`;

export function useStoryboards() {
  const cache = useRef(new Map<string, StoryboardDraft>());
  const [, refresh] = useState(0);
  const get = useCallback((media: string): StoryboardDraft => {
    if (!media) return emptyDraft;
    const cached = cache.current.get(media);
    if (cached) return cached;
    let draft = emptyDraft;
    try {
      const raw = JSON.parse(localStorage.getItem(storageKey(media)) || 'null');
      if (raw && Array.isArray(raw.shots) && typeof raw.revision === 'string') draft = raw;
    } catch { /* Browser storage may be unavailable. */ }
    cache.current.set(media, draft);
    return draft;
  }, []);
  const set = useCallback((media: string, edit: (current: StoryboardDraft) => StoryboardDraft) => {
    if (!media) return;
    const before = get(media);
    const after = edit(before);
    if (after === before) return;
    cache.current.set(media, after);
    try { localStorage.setItem(storageKey(media), JSON.stringify(after)); } catch { /* Keep the in-session draft. */ }
    refresh(value => value + 1);
  }, [get]);
  return { get, set };
}

export function blankShot(title: string): StoryboardShot {
  return { id: crypto.randomUUID(), title, target: '', visual_query_en: '', required: true, target_seconds: null, pick: null };
}

export function reorderShots(shots: StoryboardShot[], shotId: string, beforeId?: string) {
  if (shotId === beforeId) return shots;
  const shot = shots.find(item => item.id === shotId);
  if (!shot) return shots;
  const rest = shots.filter(item => item.id !== shotId);
  const offset = beforeId ? rest.findIndex(item => item.id === beforeId) : -1;
  rest.splice(offset < 0 ? rest.length : offset, 0, shot);
  return rest.every((item, i) => item === shots[i]) ? shots : rest;
}

/** Connecting an output to an input only changes the linear edit order. */
export function connectShots(shots: StoryboardShot[], from: string, to: string) {
  if (from === to || to === BOARD_START || from === BOARD_END) return shots;
  if (from === BOARD_START) return reorderShots(shots, to, shots[0]?.id);
  if (to === BOARD_END) return reorderShots(shots, from);
  const remaining = shots.filter(shot => shot.id !== to);
  const anchor = remaining.findIndex(shot => shot.id === from);
  if (anchor < 0 || remaining.length === shots.length) return shots;
  return reorderShots(shots, to, remaining[anchor + 1]?.id);
}

export function compositionRows(shots: StoryboardShot[]) {
  let at = 0;
  return shots.map(shot => {
    const start = at;
    if (shot.pick) at += shot.pick.end - shot.pick.start;
    return { shot, start, end: at };
  });
}

const dragType = 'application/x-cutliner-storyboard';
export type StoryboardDrag = { kind: 'shot'; shotId: string } | { kind: 'candidate'; runId: string; candidateId: string } | { kind: 'media'; mediaId: string };
export type DropTarget = { beforeId?: string; assignId?: string; position?: BoardPoint };

export function startStoryboardDrag(event: DragEvent, data: StoryboardDrag) {
  event.dataTransfer.effectAllowed = data.kind === 'shot' ? 'move' : 'copy';
  event.dataTransfer.setData(dragType, JSON.stringify(data));
}

export function allowStoryboardDrop(event: DragEvent, enabled: boolean) {
  if (enabled && event.dataTransfer.types.includes(dragType)) event.preventDefault();
}

export function readStoryboardDrop(event: DragEvent): StoryboardDrag | null {
  if (!event.dataTransfer.types.includes(dragType)) return null;
  event.preventDefault();
  event.stopPropagation();
  try {
    const value = JSON.parse(event.dataTransfer.getData(dragType));
    if (value.kind === 'shot' && typeof value.shotId === 'string') return value;
    if (value.kind === 'candidate' && typeof value.runId === 'string' && typeof value.candidateId === 'string') return value;
    if (value.kind === 'media' && typeof value.mediaId === 'string') return value;
  } catch { /* Ignore drags from other tabs or applications. */ }
  return null;
}

export function storyboardThumb(mediaId: string, shot: StoryboardShot) {
  if (!shot.pick) return undefined;
  return `/api/thumb/${mediaId}?t=${((shot.pick.start + shot.pick.end) / 2).toFixed(2)}`;
}
