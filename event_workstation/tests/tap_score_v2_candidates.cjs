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

function fixture(kind, score, baseline, reviews = []) {
  return { record: { kind }, score, baseline, reviews };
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

console.log('TAP SCORE V2 event grouping and auto-agreement checks passed');
