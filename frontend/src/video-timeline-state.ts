import type { StoryboardShot } from './studio-types';

export const MAX_VIDEO_TRACKS = 48;
export const MAX_VIDEO_CLIPS = 48;
export const MIN_CLIP = .1;
export const frameTime = (time: number) => Math.round(time * 25) / 25;

type Placement = { id: string; track: number; at: number };
export type SourceClip = Placement & { media_id: string; title: string; start: number; end: number;
  run_id?: string | null; candidate_id?: string | null };
type LinkedClip = Placement & { shot_id: string };
export type TimelineItem = LinkedClip | SourceClip;
export type EditTimeline = { tracks: number; clips: TimelineItem[] };
export type VisibleClip = SourceClip & { shot_id?: string; locked?: boolean };
export type ShotTimelineEdit = { id: string; range?: [number, number] };
export type TimelineSplit = { parent: string; child: string };

export const endAt = (clip: VisibleClip) => clip.at + clip.end - clip.start;
export const sequenceDuration = (clips: VisibleClip[]) => Math.max(0, ...clips.map(endAt));
export const nextTrack = (clips: VisibleClip[]) => Array.from({ length: MAX_VIDEO_TRACKS }, (_, track) => track)
  .find(track => !clips.some(clip => clip.track === track)) ?? MAX_VIDEO_TRACKS - 1;

export function previewPlaylist(clips: VisibleClip[], selected: string[]) {
  if (!selected.length) return clips;
  let at = 0;
  return clips.filter(clip => selected.includes(clip.id)).sort((a, b) => a.at - b.at || a.track - b.track || a.id.localeCompare(b.id))
    .map(clip => {
      const placed = { ...clip, at };
      at = endAt(placed);
      return placed;
    });
}

export function timelineClips(sequence: EditTimeline | null | undefined, shots: StoryboardShot[], mediaId: string): VisibleClip[] {
  const picks = new Map(shots.filter(shot => shot.pick).map(shot => [shot.id, shot]));
  const clips: VisibleClip[] = [];
  const insert = (item: LinkedClip, shot: StoryboardShot) => {
    if (shot.pick) clips.push({ ...item, media_id: mediaId, title: shot.title, locked: shot.locked,
      start: shot.pick.start, end: shot.pick.end });
  };
  for (const item of sequence?.clips ?? []) {
    if ('shot_id' in item && item.shot_id) {
      const shot = picks.get(item.shot_id);
      if (shot) { insert(item, shot); picks.delete(item.shot_id); }
    } else clips.push(item as SourceClip);
  }
  let tail = sequenceDuration(clips);
  for (const shot of picks.values()) {
    insert({ id: shot.id, shot_id: shot.id, at: tail, track: nextTrack(clips) }, shot);
    tail = endAt(clips[clips.length - 1]);
  }
  return clips;
}

export function freezeTimeline(tracks: number, clips: VisibleClip[]): EditTimeline {
  return { tracks, clips: clips.map(({ id, track, at, shot_id, start, end, media_id, title, run_id, candidate_id }) => shot_id
    ? { id, track, at, shot_id } : { id, track, at, start, end, media_id, title, run_id, candidate_id }) };
}

export function clipAt(clips: VisibleClip[], time: number) {
  return clips.reduce<VisibleClip | undefined>((front, clip) => time < clip.at || time >= endAt(clip) ? front
    : !front || clip.track > front.track || (clip.track === front.track &&
      (clip.at > front.at || (clip.at === front.at && clip.id > front.id))) ? clip : front, undefined);
}
