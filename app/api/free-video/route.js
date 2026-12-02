import { NextResponse } from 'next/server';
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';

// Free text-to-video generation backed by a public Hugging Face Gradio Space
// running on the ZeroGPU free tier. No Muapi key or credit card is involved.
//
// The Space is a third-party public service: it can queue, rate-limit or go
// offline. Override it with HF_VIDEO_SPACE (owner/name) if needed.

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

const DEFAULT_MODEL_ID = 'hf-wan2.2-t2v';

const SPACES = {
  'hf-wan2.2-t2v': {
    space: process.env.HF_VIDEO_SPACE || 'Upsampler/wan-2-2-14b-text-to-video',
    apiName: 'generate_video',
    label: 'Wan 2.2 Fast (Hugging Face ZeroGPU)',
  },
};

const ASPECT_RATIOS = {
  '16:9': '16:9 (832x480)',
  '9:16': '9:16 (480x832)',
  '1:1': '1:1 (640x640)',
  '4:3': '4:3 (768x576)',
  '3:4': '3:4 (576x768)',
};
const ASPECT_RATIO_VALUES = Object.values(ASPECT_RATIOS);

const DEFAULT_NEGATIVE_PROMPT =
  'low quality, blurry, distorted, deformed, watermark, text, logo, jpeg artifacts';
const JOB_TTL_MS = 60 * 60 * 1000;
const JOB_TIMEOUT_MS = 20 * 60 * 1000;
const SUBMIT_TIMEOUT_MS = 60 * 1000;
// Optional: a free Hugging Face account token raises the ZeroGPU quota a lot.
// Create one at https://huggingface.co/settings/tokens (read scope is enough).
// The token can come from HF_TOKEN on the server, or be supplied per request by
// a browser that stored one in localStorage (see components/freeMode.mjs).
const HF_TOKEN = process.env.HF_TOKEN || '';

const QUOTA_HINT =
  'The free Hugging Face Space could not run this job. This usually means the anonymous ZeroGPU quota is used up — wait a few minutes and try again, or add a free Hugging Face token (HF_TOKEN) for more quota.';

function normalizeToken(value) {
  const token = String(value || '').trim();
  // Hugging Face user tokens start with hf_. Anything else is ignored so a
  // stray value can never be forwarded as a bearer token.
  return /^hf_[A-Za-z0-9]+$/.test(token) ? token : '';
}

function resolveToken(body, request) {
  return (
    normalizeToken(body?.hf_token) ||
    normalizeToken(request?.headers?.get?.('x-hf-token')) ||
    normalizeToken(HF_TOKEN)
  );
}

function hfHeaders(token, extra = {}) {
  const headers = { ...extra };
  if (token) headers.Authorization = `Bearer ${token}`;
  return headers;
}

// A module-global store survives dev hot reloads better than module locals.
function jobStore() {
  if (!globalThis.__ogaFreeVideoJobs) globalThis.__ogaFreeVideoJobs = new Map();
  return globalThis.__ogaFreeVideoJobs;
}

function spaceBase(space) {
  const subdomain = String(space).toLowerCase().replace(/[^a-z0-9]+/g, '-');
  return `https://${subdomain}.hf.space`;
}

function clampNumber(value, min, max, fallback) {
  const number = Number(value);
  if (!Number.isFinite(number)) return fallback;
  return Math.min(max, Math.max(min, number));
}

function buildGradioData(body = {}) {
  const prompt = String(body.prompt || '').trim();
  if (!prompt) throw new Error('A prompt is required to generate a video.');

  const rawAspect = String(body.aspect_ratio || '16:9').trim();
  const aspectRatio =
    ASPECT_RATIOS[rawAspect] ||
    (ASPECT_RATIO_VALUES.includes(rawAspect) ? rawAspect : ASPECT_RATIOS['16:9']);

  // The Space signature is:
  // prompt, aspect_ratio, steps, negative_prompt, duration_seconds,
  // guidance_scale, guidance_scale_2, seed, randomize_seed
  return [
    prompt,
    aspectRatio,
    Math.round(clampNumber(body.steps, 1, 12, 4)),
    String(body.negative_prompt || DEFAULT_NEGATIVE_PROMPT).trim() || DEFAULT_NEGATIVE_PROMPT,
    clampNumber(body.duration, 0.5, 5, 3),
    1,
    1,
    Number.isFinite(Number(body.seed)) ? Math.round(Number(body.seed)) : 42,
    body.seed === undefined || body.seed === null || body.seed === '' || Number(body.seed) === -1,
  ];
}

async function submitToSpace(spaceConfig, data, token) {
  const base = spaceBase(spaceConfig.space);
  const response = await fetch(`${base}/gradio_api/call/${spaceConfig.apiName}`, {
    method: 'POST',
    headers: hfHeaders(token, { 'Content-Type': 'application/json' }),
    body: JSON.stringify({ data }),
    signal: AbortSignal.timeout(SUBMIT_TIMEOUT_MS),
  });

  if (!response.ok) {
    const detail = await response.text().catch(() => '');
    throw new Error(
      `Hugging Face rejected the request (${response.status}). ${detail.slice(0, 300)}`.trim(),
    );
  }

  const payload = await response.json().catch(() => null);
  if (!payload?.event_id) throw new Error('Hugging Face did not return an event id.');
  return { base, eventId: payload.event_id };
}

function parseSseEvents(text) {
  let completed = null;
  let error = null;

  for (const rawBlock of String(text).split(/\r?\n\r?\n/)) {
    const block = rawBlock.trim();
    if (!block) continue;

    let event = 'message';
    const dataLines = [];
    for (const line of block.split(/\r?\n/)) {
      if (line.startsWith('event:')) event = line.slice(6).trim();
      else if (line.startsWith('data:')) dataLines.push(line.slice(5).replace(/^\s/, ''));
    }
    if (dataLines.length === 0) continue;

    const data = dataLines.join('\n');
    if (event === 'complete') completed = data;
    else if (event === 'error') error = data;
  }

  return { completed, error };
}

function sseErrorMessage(raw) {
  if (!raw) return '';
  const text = String(raw).trim();
  if (!text || text === 'null' || text === 'undefined') return '';

  try {
    const parsed = JSON.parse(text);
    if (parsed == null) return '';
    const candidates = [
      parsed?.error,
      parsed?.message,
      parsed?.data?.error,
      parsed?.data?.message,
      Array.isArray(parsed) ? parsed[0] : null,
    ];
    for (const candidate of candidates) {
      if (typeof candidate === 'string' && candidate.trim()) return candidate.trim();
      if (candidate && typeof candidate?.message === 'string') return candidate.message;
    }
    return '';
  } catch {
    // Not JSON: use the raw text (Gradio sometimes sends plain strings).
    return text.slice(0, 500);
  }
}

function parseSseData(value) {
  if (typeof value !== 'string') return value;
  try {
    return JSON.parse(value);
  } catch {
    return value;
  }
}

function normalizeFileUrl(value, base) {
  let node = value;
  if (node && !Array.isArray(node) && Array.isArray(node.data)) node = node.data;
  if (Array.isArray(node)) node = node[0];

  if (typeof node === 'string') {
    if (/^https?:\/\//i.test(node)) return node;
    if (node.startsWith('/')) return `${base}${node}`;
    return `${base}/gradio_api/file=${node}`;
  }
  if (node && typeof node === 'object') {
    if (typeof node.url === 'string' && node.url) return node.url;
    if (typeof node.path === 'string' && node.path) return `${base}/gradio_api/file=${node.path}`;
  }
  return null;
}

// Copy the Space's temporary file into public/ so history links keep working
// after the Space cleans up /tmp.
async function persistVideo(remoteUrl, jobId) {
  const response = await fetch(remoteUrl, { signal: AbortSignal.timeout(120_000) });
  if (!response.ok) throw new Error(`Could not download the generated video (${response.status}).`);
  const buffer = Buffer.from(await response.arrayBuffer());
  const directory = path.join(process.cwd(), 'public', 'free-videos');
  await mkdir(directory, { recursive: true });
  const filename = `${jobId}.mp4`;
  await writeFile(path.join(directory, filename), buffer);
  return `/free-videos/${filename}`;
}

async function runJob(jobId, spaceConfig, data, token) {
  const store = jobStore();
  try {
    store.set(jobId, { status: 'submitting', startedAt: Date.now() });

    const { base, eventId } = await submitToSpace(spaceConfig, data, token);
    store.set(jobId, {
      status: 'processing',
      startedAt: Date.now(),
      eventId,
      space: spaceConfig.space,
    });

    const response = await fetch(`${base}/gradio_api/call/${spaceConfig.apiName}/${eventId}`, {
      headers: hfHeaders(token, { Accept: 'text/event-stream' }),
      signal: AbortSignal.timeout(JOB_TIMEOUT_MS),
    });
    if (!response.ok) throw new Error(`Hugging Face stream failed (${response.status}).`);

    const text = await response.text();
    const { completed, error } = parseSseEvents(text);
    if (error) throw new Error(sseErrorMessage(error) || QUOTA_HINT);
    if (!completed) throw new Error('The free Hugging Face Space finished without returning a video.');

    const remoteUrl = normalizeFileUrl(parseSseData(completed), base);
    if (!remoteUrl) throw new Error('The free Hugging Face Space returned an unexpected result.');

    let url = remoteUrl;
    try {
      url = await persistVideo(remoteUrl, jobId);
    } catch (persistError) {
      console.warn('[free-video] could not copy video locally:', persistError.message);
    }

    store.set(jobId, { status: 'completed', url, remoteUrl, startedAt: Date.now() });
  } catch (error) {
    const message =
      error?.name === 'TimeoutError' || error?.name === 'AbortError'
        ? 'The free Hugging Face Space took too long to respond. It is probably busy — try again in a few minutes.'
        : error?.message || 'Free video generation failed.';
    store.set(jobId, { status: 'failed', error: message, startedAt: Date.now() });
  }
}

export async function POST(request) {
  let body;
  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ error: 'Invalid JSON body.' }, { status: 400 });
  }

  const modelId = String(body?.model || DEFAULT_MODEL_ID);
  const spaceConfig = SPACES[modelId] || SPACES[DEFAULT_MODEL_ID];

  let data;
  try {
    data = buildGradioData(body);
  } catch (error) {
    return NextResponse.json({ error: error.message }, { status: 400 });
  }

  const jobId =
    globalThis.crypto?.randomUUID?.() ||
    `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;

  jobStore().set(jobId, { status: 'submitting', startedAt: Date.now() });

  // Detached job: the client polls GET ?request_id=... for progress.
  void runJob(jobId, spaceConfig, data, resolveToken(body, request));

  return NextResponse.json({
    request_id: jobId,
    status: 'submitting',
    provider: 'huggingface',
    free: true,
    space: spaceConfig.space,
  });
}

export async function GET(request) {
  const { searchParams } = new URL(request.url);
  const requestId = searchParams.get('request_id');
  const store = jobStore();

  const now = Date.now();
  for (const [id, job] of store) {
    if (now - (job.startedAt || now) > JOB_TTL_MS) store.delete(id);
  }

  if (!requestId) {
    return NextResponse.json({
      provider: 'huggingface',
      free: true,
      models: Object.entries(SPACES).map(([id, config]) => ({
        id,
        space: config.space,
        label: config.label,
      })),
      usage: 'POST { model, prompt, aspect_ratio, duration, steps, negative_prompt } then poll ?request_id=...',
    });
  }

  const job = store.get(requestId);
  if (!job) {
    return NextResponse.json(
      { status: 'unknown', error: 'Unknown or expired request id. Start a new generation.' },
      { status: 404 },
    );
  }

  if (job.status === 'completed') {
    return NextResponse.json({ status: 'completed', url: job.url, remoteUrl: job.remoteUrl });
  }
  if (job.status === 'failed') {
    return NextResponse.json({ status: 'failed', error: job.error });
  }
  return NextResponse.json({ status: job.status });
}
