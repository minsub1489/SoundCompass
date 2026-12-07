export const CSV_HEADER =
  'participant_id,condition,map,audio_output,started_at,crates,kills,deaths,damage_taken,surprise_hits,' +
  'mean_orient_ms,median_orient_ms,orient_samples,grace_engagements,grace_survived';

export function csvField(value) {
  const s = value === null || value === undefined ? '' : String(value);
  return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

export function toCsv(round) {
  const s = round.stats;
  const row = [
    round.participantId, round.condition, round.mapId, round.audioOutput, localIsoString(round.startedAt),
    s.crates, s.kills, s.deaths, s.damageTaken, s.surpriseHits,
    round.meanOrientMs ?? '', round.medianOrientMs ?? '', s.orientSamplesMs.length,
    s.graceEngagements, s.graceSurvived,
  ].map(csvField).join(',');
  // BOM so Excel opens Korean text as UTF-8.
  return '﻿' + CSV_HEADER + '\r\n' + row + '\r\n';
}

export function toEventsJsonl(round) {
  return round.soundLog.map(row => JSON.stringify(row)).join('\n') + (round.soundLog.length ? '\n' : '');
}

const pad = n => String(n).padStart(2, '0');

// Local wall-clock time with its UTC offset, e.g. 2026-12-01T19:20:30+09:00, so it lines up with survey times.
export function localIsoString(d) {
  const off = -d.getTimezoneOffset(), sign = off >= 0 ? '+' : '-', a = Math.abs(off);
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}${sign}${pad(Math.floor(a / 60))}:${pad(a % 60)}`;
}

function baseFilename(round) {
  const d = round.startedAt;
  const stamp = `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`;
  const safe = s => String(s).replace(/[\/:*?"<>|\s]/g, '_');
  return `${safe(round.participantId)}_${safe(round.mapId)}_${stamp}`;
}

export function csvFilename(round) {
  return `${baseFilename(round)}.csv`;
}

export function eventsFilename(round) {
  return `${baseFilename(round)}_events.jsonl`;
}

function triggerDownload(content, mime, filename) {
  const url = URL.createObjectURL(new Blob([content], { type: mime }));
  const a = Object.assign(document.createElement('a'), { href: url, download: filename });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function downloadCsv(round) {
  if (round.isPractice) return;
  triggerDownload(toCsv(round), 'text/csv;charset=utf-8', csvFilename(round));
}

export function downloadEventsJsonl(round) {
  if (round.isPractice) return;
  triggerDownload(toEventsJsonl(round), 'application/x-ndjson;charset=utf-8', eventsFilename(round));
}
