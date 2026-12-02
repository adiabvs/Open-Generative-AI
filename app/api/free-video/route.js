import { NextResponse } from 'next/server';
import { mkdir, readdir, unlink, writeFile } from 'node:fs/promises';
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
    label: 'Wan 2.2 Fast (Free, up to 5s)',
    buildData: wanData,
  },
  'hf-ltx2.5-t2v': {
    space: process.env.HF_LTX_VIDEO_SPACE || 'munavirkk/ltx-2-5-video-studio',
    apiName: 'generate_t2v',
    label: 'LTX 2.5 (Free, up to 10s / 15s auto)',
    buildData: ltxData,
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

// LTX 2.5 accepts arbitrary multiples of 64 up to 1920 px. These keep the
// same aspect vocabulary as the rest of the app.
const LTX_RESOLUTIONS = {
  '16:9': { width: 1472, height: 832 },
  '9:16': { width: 832, height: 1472 },
  '1:1': { width: 1024, height: 1024 },
  '4:3': { width: 1152, height: 896 },
  '3:4': { width: 896, height: 1152 },
};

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
  'Free Hugging Face GPU quota is used up for this visitor. Add a free Hugging Face token in Settings (Change API key) for more daily quota, or wait for the quota to reset.';

function friendlySpaceError(message) {
  const text = String(message || '').trim();
  if (!text || text === 'null' || text === 'undefined') return '';
  if (/zerogpu|quota|runs limit|exceeded|authenticate with a hugging face token/i.test(text)) {
    return QUOTA_HINT;
  }
  return text;
}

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

function pickWanAspect(value) {
  const raw = String(value || '16:9').trim();
  return (
    ASPECT_RATIOS[raw] ||
    (ASPECT_RATIO_VALUES.includes(raw) ? raw : ASPECT_RATIOS['16:9'])
  );
}

function pickLtxResolution(value) {
  const raw = String(value || '16:9').trim();
  return LTX_RESOLUTIONS[raw] || LTX_RESOLUTIONS['16:9'];
}

function cleanPrompt(body) {
  const prompt = String(body.prompt || '').trim();
  if (!prompt) throw new Error('A prompt is required to generate a video.');
  return prompt;
}

function wanData(body = {}) {
  // The Space signature is:
  // prompt, aspect_ratio, steps, negative_prompt, duration_seconds,
  // guidance_scale, guidance_scale_2, seed, randomize_seed
  return [
    cleanPrompt(body),
    pickWanAspect(body.aspect_ratio),
    Math.round(clampNumber(body.steps, 1, 12, 4)),
    String(body.negative_prompt || DEFAULT_NEGATIVE_PROMPT).trim() || DEFAULT_NEGATIVE_PROMPT,
    clampNumber(body.duration, 0.5, 5, 3),
    1,
    1,
    Number.isFinite(Number(body.seed)) ? Math.round(Number(body.seed)) : 42,
    body.seed === undefined || body.seed === null || body.seed === '' || Number(body.seed) === -1,
  ];
}

function ltxData(body = {}) {
  // The Space signature is:
  // prompt, width, height, duration_seconds, auto_len, seed, decoder
  const { width, height } = pickLtxResolution(body.aspect_ratio);
  return [
    cleanPrompt(body),
    width,
    height,
    clampNumber(body.duration, 1, 10, 3),
    Boolean(body.auto_len),
    Number.isFinite(Number(body.seed)) ? Math.round(Number(body.seed)) : 42,
    'conv',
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

const FREE_VIDEO_URL_PREFIX = '/free-videos/';
const SAFE_FILENAME = /^[A-Za-z0-9._-]+\.mp4$/i;

function localPathForFreeVideo(url) {
  const raw = String(url || '');
  if (!raw.startsWith(FREE_VIDEO_URL_PREFIX)) return null;
  const filename = raw.slice(FREE_VIDEO_URL_PREFIX.length);
  // Only a plain file name inside public/free-videos is allowed — never a
  // path fragment, so a crafted URL cannot delete anything outside that folder.
  if (!SAFE_FILENAME.test(filename) || path.basename(filename) !== filename) return null;
  return path.join(process.cwd(), 'public', 'free-videos', filename);
}

async function deleteFreeVideoFile(url) {
  const filePath = localPathForFreeVideo(url);
  if (!filePath) return false;
  try {
    await unlink(filePath);
    return true;
  } catch (error) {
    if (error?.code === 'ENOENT') return false;
    throw error;
  }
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
    if (error) throw new Error(friendlySpaceError(sseErrorMessage(error)) || QUOTA_HINT);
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
    const raw =
      error?.name === 'TimeoutError' || error?.name === 'AbortError'
        ? 'The free Hugging Face Space took too long to respond. It is probably busy — try again in a few minutes.'
        : error?.message || 'Free video generation failed.';
    const message = friendlySpaceError(raw) || raw;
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
    data = spaceConfig.buildData(body);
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
      usage: 'POST { model, prompt, aspect_ratio, duration, auto_len, steps, negative_prompt, hf_token } then poll ?request_id=...',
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

// Deletes locally persisted free videos. Accepts:
//   DELETE ?url=/free-videos/<id>.mp4   — one file
//   DELETE ?all=1                       — every .mp4 in public/free-videos
//   DELETE with JSON body { "urls": [...] } — a batch from the gallery
export async function DELETE(request) {
  const { searchParams } = new URL(request.url);
  let urls = [];

  if (searchParams.get('all') === '1') {
    const directory = path.join(process.cwd(), 'public', 'free-videos');
    const names = await readdir(directory).catch(() => []);
    urls = names
      .filter((name) => SAFE_FILENAME.test(name))
      .map((name) => `${FREE_VIDEO_URL_PREFIX}${name}`);
  } else {
    const single = searchParams.get('url');
    if (single) {
      urls = [single];
    } else {
      try {
        const body = await request.json();
        if (Array.isArray(body?.urls)) urls = body.urls;
      } catch {
        urls = [];
      }
    }
  }

  let deleted = 0;
  for (const url of urls.slice(0, 500)) {
    try {
      if (await deleteFreeVideoFile(url)) deleted += 1;
    } catch (error) {
      console.warn('[free-video] could not delete file:', error.message);
    }
  }

  // Drop completed job records that pointed at the removed files so polling
  // cannot resurrect a link to a deleted video.
  const store = jobStore();
  const removed = new Set(urls);
  for (const [id, job] of store) {
    if (job?.url && removed.has(job.url)) store.delete(id);
  }

  return NextResponse.json({ deleted });
}
