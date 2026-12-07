import { ROUND_SECONDS, PRACTICE_SECONDS } from './config.js';

export function isSurpriseHit(inView, lineOfSightBlocked) {
  return !inView || lineOfSightBlocked;
}

export function soundIdToOverlayClass(soundId) {
  if (soundId.endsWith('_shot')) return 'Gunshot';
  if (soundId.startsWith('step_') || soundId === 'land') return 'Footstep';
  if (soundId.startsWith('door_')) return 'Door';
  if (soundId === 'rifle_reload' || soundId === 'shotgun_pump' || soundId === 'sniper_bolt') return 'Reload';
  if (soundId.startsWith('knife_') || soundId === 'bullet_whiz') return 'Throwable';
  if (soundId === 'bullet_impact') return 'Impact';
  if (soundId === 'crate_pickup') return 'Item';
  return 'Other';
}

export class Round {
  constructor({ participantId, condition, mapId, audioOutput, isPractice, startedAt }) {
    Object.assign(this, { participantId, condition, mapId, audioOutput, isPractice, startedAt });
    this.durationS = isPractice ? PRACTICE_SECONDS : ROUND_SECONDS;
    this.elapsedS = 0;
    this._paused = false;
    this.stats = {
      crates: 0,
      kills: 0,
      deaths: 0,
      damageTaken: 0,
      surpriseHits: 0,
      orientSamplesMs: [],
      graceEngagements: 0,
      graceSurvived: 0,
    };
    this.soundLog = [];
    this._nextSoundEventId = 1;
  }

  tick(dt) { if (!this._paused) this.elapsedS = Math.min(this.durationS, this.elapsedS + dt); }
  pause() { this._paused = true; }
  resume() { this._paused = false; }
  get paused() { return this._paused; }
  get remainingS() { return this.durationS - this.elapsedS; }
  get finished() { return this.elapsedS >= this.durationS; }

  addCrate() { if (!this.finished) this.stats.crates++; }
  addKill() { if (!this.finished) this.stats.kills++; }
  addDeath() { if (!this.finished) this.stats.deaths++; }
  addDamage(amount, surprise) {
    if (this.finished) return;
    this.stats.damageTaken += amount;
    if (surprise) this.stats.surpriseHits++;
  }

  recordOrient(ms) {
    if (this.finished || !Number.isFinite(ms) || ms < 0) return;
    this.stats.orientSamplesMs.push(Math.round(ms));
  }

  addGraceEngagement() { if (!this.finished) this.stats.graceEngagements++; }
  addGraceSurvived() { if (!this.finished) this.stats.graceSurvived++; }

  get meanOrientMs() {
    const arr = this.stats.orientSamplesMs;
    return arr.length ? Math.round(arr.reduce((a, b) => a + b, 0) / arr.length) : null;
  }

  get medianOrientMs() {
    const arr = this.stats.orientSamplesMs;
    if (!arr.length) return null;
    const sorted = [...arr].sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    return sorted.length % 2 ? sorted[mid] : Math.round((sorted[mid - 1] + sorted[mid]) / 2);
  }

  recordSoundEvent({ soundId, az, distM, elevM = 0, occluded = false, level = 0.7 }) {
    if (this.finished) return;
    const distBin = distM < 5 ? 'near' : (distM < 15 ? 'mid' : 'far');
    const id = this._nextSoundEventId++;
    this.soundLog.push({
      recv: Number(this.elapsedS.toFixed(4)),
      msg: {
        v: 1,
        src: 'webtestbed',
        mode: 'ground_truth',
        t: Number(this.elapsedS.toFixed(4)),
        events: [{
          id,
          cls: soundIdToOverlayClass(soundId),
          sound_id: soundId,
          conf: 1.0,
          az: Number(az.toFixed(2)),
          fb: 1.0,
          dist_m: Number(distM.toFixed(2)),
          dist_bin: distBin,
          dist_src: 'webtestbed',
          elev_m: Number(elevM.toFixed(2)),
          level: Number(Math.max(0, Math.min(1, level)).toFixed(3)),
          muffled: occluded ? 1.0 : 0.0,
        }],
      },
    });
  }
}
