'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const html = fs.readFileSync('event_workstation/tap_score_v2.html', 'utf8');
const start = html.indexOf('function computeCandidates(data){');
assert.notEqual(start, -1, 'computeCandidates must exist in the review page');
const end = html.indexOf('\n}', start);
assert.notEqual(end, -1, 'computeCandidates must have a closing brace');
const source = html.slice(start, end + 2);
const computeCandidates = vm.runInNewContext('(' + source + ')');

const manualStart = html.indexOf('function manualCandidate(data,index){');
assert.notEqual(manualStart, -1, 'manualCandidate must exist in the review page');
const manualEnd = html.indexOf('\n}', manualStart);
assert.notEqual(manualEnd, -1, 'manualCandidate must have a closing brace');
const manualSource = html.slice(manualStart, manualEnd + 2);
const manualCandidate = vm.runInNewContext('(' + manualSource + ')');

function fixture(kind, score, baseline, reviews = [], t = null) {
  return { record: { kind }, score, baseline, reviews, ...(t ? { t } : {}) };
}
function zeros(n, value = 0) { return Array(n).fill(value); }
function setRange(a, lo, hi, value) {
  for (let i = lo; i <= hi; i++) a[i] = value;
}

{
  const score = zeros(64, 0.1);
  // Three local maxima in one physical spike must create one decision.
  [0.82, 0.55, 0.76, 0.56, 0.91, 0.54, 0.72].forEach((v, i) => { score[20 + i] = v; });
  const result = computeCandidates(fixture('TAP', score, zeros(64)));
  assert.equal(result.candidates.length, 1);
  assert.equal(result.stats.reviewModelEvents, 1);
  assert.equal(result.candidates[0].lo, 16);
  assert.equal(result.candidates[0].hi, 30);
}

{
  const score = zeros(64, 0.1);
  // A short dip below the candidate threshold must not split one tap into two.
  score[20] = 0.82;
  score[21] = 0.2;
  score[22] = 0.76;
  const result = computeCandidates(fixture('TAP', score, zeros(64)));
  assert.equal(result.candidates.length, 1);
  assert.equal(result.stats.reviewModelEvents, 1);
}

{
  const score = zeros(64, 0.1);
  score[20] = 0.8;
  score[29] = 0.9;
  const result = computeCandidates(fixture('TAP', score, zeros(64)));
  assert.equal(result.candidates.length, 2, 'fast double taps 9 samples apart remain separate');
}

{
  const baseline = zeros(48);
  const score = zeros(48, 0.2);
  setRange(baseline, 10, 18, 1);
  setRange(score, 10, 18, 0.97);
  const result = computeCandidates(fixture('TAP', score, baseline));
  assert.equal(result.candidates.length, 0, 'clear V10 + cross-fit TAP agreement is not reviewed');
  assert.equal(result.stats.autoPositiveEvents, 1);
  assert.equal(result.stats.autoNegativeRows, 39);
}

{
  const baseline = zeros(64);
  const score = zeros(64, 0.2);
  // Fragmented seed labels around one physical contact remain one review.
  [1, 1, 0, 1, 1, 0, 1, 1].forEach((v, i) => { baseline[20 + i] = v; });
  const result = computeCandidates(fixture('TAP', score, baseline));
  assert.equal(result.candidates.length, 1);
  assert.equal(result.stats.reviewPositiveEvents, 1);
}

{
  const baseline = zeros(48);
  const score = zeros(48, 0.2);
  setRange(baseline, 10, 18, 1);
  setRange(score, 10, 18, 0.97);
  const tap = computeCandidates(fixture('SWIPE', score, baseline.map((v, i) => i >= 10 && i <= 18 ? 1 : 0)));
  assert.equal(tap.candidates.length, 1, 'SWIPE uses the stricter >0.98 positive agreement threshold');
  setRange(score, 10, 18, 0.99);
  const swipe = computeCandidates(fixture('SWIPE', score, baseline.map((v, i) => i >= 10 && i <= 18 ? 1 : 0)));
  assert.equal(swipe.candidates.length, 0);
  assert.equal(swipe.stats.autoPositiveEvents, 1);
}

{
  const baseline = zeros(48);
  const score = zeros(48, 0.2);
  setRange(baseline, 10, 18, 1);
  const result = computeCandidates(fixture('TAP', score, baseline));
  assert.equal(result.candidates.length, 1, 'low score on a V10 TAP is reviewed as a disagreement');
  assert.equal(result.stats.reviewPositiveEvents, 1);
}

{
  const score = zeros(48, 0.2);
  setRange(score, 10, 18, 0.9);
  const baseline = zeros(48);
  const initial = computeCandidates(fixture('TAP', score, baseline));
  assert.equal(initial.candidates.length, 1, 'model-positive / V10-negative disagreement is reviewed');
  const reviewed = computeCandidates(fixture('TAP', score, baseline, [{lo: 6, hi: 22}]));
  assert.equal(reviewed.candidates.length, 0, 'saved decision removes the event from the queue');
}

{
  const baseline = zeros(64);
  const score = zeros(64, 0.1);
  // The V10 seed sits on the shoulder; review must point to the nearby maximum.
  baseline[20] = 1;
  score[20] = 0.20;
  score[21] = 0.28;
  score[22] = 0.35;
  score[23] = 0.42;
  score[24] = 0.46;
  const result = computeCandidates(fixture('TAP', score, baseline));
  assert.equal(result.candidates.length, 1);
  assert.equal(result.candidates[0].peak, 24, 'anchor is the nearby score maximum, not the V10 seed row');
}

{
  const baseline = zeros(160);
  const score = zeros(160, 0.1);
  // Many suspect V10 taps are capped to two representative anchors.
  for (const p of [10, 35, 60, 85, 110, 135]) {
    baseline[p] = 1;
    score[p] = 0.1 + p / 1000;
  }
  const result = computeCandidates(fixture('TAP', score, baseline));
  assert.equal(result.candidates.length, 2, 'never ask for a decision on every tap in a recording');
  assert.equal(result.candidates[0].peak, 10, 'show the weakest V10-positive event first');
  assert.equal(result.candidates[1].peak, 35, 'show the second-weakest V10-positive event next');
}

{
  const baseline = zeros(128);
  const score = zeros(128, 0.1);
  baseline[20] = 1;
  score[20] = 0.2;
  setRange(score, 70, 76, 0.9);
  const result = computeCandidates(fixture('TAP', score, baseline));
  assert.equal(result.candidates.length, 2);
  assert.equal(result.candidates[0].source, 'model-positive', 'one possible missed tap anchor is included');
  assert.equal(result.candidates[1].source, 'v10-positive', 'one suspect V10 positive anchor is included');
}

assert.match(html, /selectedRange=\{lo:candidate\.peak,hi:candidate\.peak\}/,
  'human review must label only the exact peak anchor sample');
assert.match(html, /const missed=out\.filter/);
assert.match(html, /if\(chosen\.length>=2\)break/,
  'review must be capped at two anchor decisions per recording');
console.log('TAP SCORE V2 peak anchors, review budget and auto-agreement checks passed');



{
  const score = zeros(64, 0.1);
  const baseline = zeros(64);
  const t = Array.from({ length: 64 }, (_, i) => i < 20 ? i * 4.4 : 1100 + (i - 20) * 4.4);
  const data = fixture('TAP', score, baseline, [], t);
  const anchor = manualCandidate(data, 40);
  assert.equal(anchor.lo, 40);
  assert.equal(anchor.hi, 40);
  assert.equal(anchor.peak, 40);
  assert.equal(anchor.source, 'manual');
  assert.equal(manualCandidate(data, 5), null, 'feature-history warmup cannot be labeled');
  data.reviews = [{ lo: 40, hi: 40 }];
  assert.equal(manualCandidate(data, 40), null, 'saved anchors cannot be silently overwritten');
}

{
  const score = zeros(64, 0.1);
  const baseline = zeros(64);
  baseline[5] = 1;
  baseline[40] = 1;
  const t = Array.from({ length: 64 }, (_, i) => i < 20 ? i * 4.4 : 1100 + (i - 20) * 4.4);
  const result = computeCandidates(fixture('TAP', score, baseline, [], t));
  assert.equal(result.candidates.length, 1);
  assert.equal(result.candidates[0].peak, 40, 'pre-warmup seed events are not sent for review');
}

assert.match(html, /selectManualAnchor\(k\)/, 'plots must support manual exact anchors');
assert.match(html, /selectManualAnchor\(viewCenter\)/, 'keyboard M must place an anchor at the current center');
console.log('TAP SCORE V2 manual anchors and warmup protection checks passed');
