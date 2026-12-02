/** @type {import('next').NextConfig} */
const nextConfig = {
  transpilePackages: ['studio', 'ai-agent', 'workflow-builder', 'design-agent'],
  // ffmpeg-static resolves a binary path at runtime; keep it out of the bundle
  // so the long-form free video route can stitch clips.
  serverExternalPackages: ['ffmpeg-static'],
};

export default nextConfig;
