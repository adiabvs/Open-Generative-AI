// Sentinel stored in place of a Muapi key when the user chooses to browse the
// studio without one. Only free providers (Hugging Face ZeroGPU) work in this
// mode; paid Muapi models require a real key.
export const FREE_MODE_KEY = 'free-huggingface-mode';

// Optional free Hugging Face token used to raise the ZeroGPU daily quota.
// Stored in localStorage and forwarded to /api/free-video.
export const HF_TOKEN_STORAGE_KEY = 'oga_huggingface_token';

export function isFreeModeKey(value) {
  return value === FREE_MODE_KEY;
}
