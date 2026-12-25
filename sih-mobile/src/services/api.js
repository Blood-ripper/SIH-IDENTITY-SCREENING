import axios from 'axios';

/**
 * Backend base URL, resolved in priority order:
 *
 *   1. A value saved in the browser (set on the live page via the API-URL box).
 *      This lets one deployed build point at any backend without rebuilding.
 *   2. VITE_API_BASE_URL, inlined at build time.
 *   3. http://127.0.0.1:5000, which is what `npm run dev` expects.
 */
const STORAGE_KEY = 'sih.apiBaseUrl';
const BUILD_DEFAULT =
  import.meta.env?.VITE_API_BASE_URL?.replace(/\/+$/, '') || 'http://127.0.0.1:5000';

const clean = (url) => (url || '').trim().replace(/\/+$/, '');

function readStored() {
  try {
    return clean(window.localStorage.getItem(STORAGE_KEY));
  } catch {
    return '';
  }
}

export function getApiBaseUrl() {
  return readStored() || BUILD_DEFAULT;
}

/** Persist (or clear, when passed empty) the API URL and apply it immediately. */
export function setApiBaseUrl(url) {
  const value = clean(url);
  try {
    if (value) {
      window.localStorage.setItem(STORAGE_KEY, value);
    } else {
      window.localStorage.removeItem(STORAGE_KEY);
    }
  } catch {
    /* storage unavailable (private mode) - fall back to this session only */
  }
  apiClient.defaults.baseURL = getApiBaseUrl();
  return getApiBaseUrl();
}

export const buildDefaultBaseUrl = BUILD_DEFAULT;

const apiClient = axios.create({
  baseURL: getApiBaseUrl(),
  // Face embedding + OCR on a cold-started free-tier instance can take a while.
  timeout: 60000,
  headers: { 'Content-Type': 'application/json' },
});

export const checkHealth = async () => {
  const response = await apiClient.get('/health');
  return response.data;
};

export const verifyIdentity = async (documentBase64, selfieBase64, docType = 'PASSPORT') => {
  const response = await apiClient.post('/api/v1/verify/identity', {
    document: { type: docType, file: documentBase64 },
    biometric: { selfie: selfieBase64 },
  });
  return response.data;
};

export const checkDocument = async (documentBase64, docType) => {
  const response = await apiClient.post(
    '/api/v1/document/check',
    { document: { type: docType, file: documentBase64 } },
    // Reading the text on a card can take a while on a cold, shared-CPU instance.
    { timeout: 90000 },
  );
  return response.data;
};

export const getLivenessChallenge = async () => {
  const response = await apiClient.get('/api/v1/liveness/challenge');
  return response.data;
};

/** Where is the head pointing in this frame? Polled while the person is guided. */
export const checkPose = async (frameBase64) => {
  const response = await apiClient.post(
    '/api/v1/liveness/pose',
    { frame: frameBase64 },
    { timeout: 15000 },
  );
  return response.data;
};

export const verifyLive = async (documentBase64, capture, docType = 'PASSPORT') => {
  const response = await apiClient.post(
    '/api/v1/verify/live',
    {
      document: { type: docType, file: documentBase64 },
      biometric: {
        frames: capture.frames,
        frame_steps: capture.frameSteps,
        challenge: capture.challenge,
      },
    },
    // Several frames are run through face detection on a possibly cold instance.
    { timeout: 120000 },
  );
  return response.data;
};

const withKey = (key) => (key ? { 'X-API-Key': key } : {});

export const listSubmissions = async (key, limit = 100) => {
  const response = await apiClient.get('/api/v1/submissions', {
    params: { limit },
    headers: withKey(key),
  });
  return response.data;
};

export const submitDecision = async (key, submissionId, { officerId, decision, notes }) => {
  const response = await apiClient.post(
    `/api/v1/submissions/${submissionId}/decision`,
    { officer_id: officerId, decision, notes },
    { headers: withKey(key) },
  );
  return response.data;
};

/** Download the verification log: format is 'html' (printable), 'csv' or 'json'. */
export const downloadReport = async (key, format) => {
  let response;
  try {
    response = await apiClient.get('/api/v1/report', {
      params: { format },
      headers: withKey(key),
      responseType: 'blob',
    });
  } catch (err) {
    // An error body arrives as a Blob too; unwrap it so callers see the message.
    if (err?.response?.data instanceof Blob) {
      try {
        err.response.data = JSON.parse(await err.response.data.text());
      } catch {
        /* not JSON - leave as is */
      }
    }
    throw err;
  }
  const stamp = new Date().toISOString().slice(0, 16).replace(/[-:T]/g, '');
  const url = URL.createObjectURL(response.data);
  const link = document.createElement('a');
  link.href = url;
  link.download = `verification-${format === 'html' ? 'report' : 'log'}-${stamp}.${format}`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
};

/** Who does this key belong to? {role: personal|shared|open, officer_id, can_rule, ...} */
export const getWhoami = async (key) => {
  const response = await apiClient.get('/api/v1/officer/whoami', { headers: withKey(key) });
  return response.data;
};

export const getStats = async (key) => {
  const response = await apiClient.get('/api/v1/stats', { headers: withKey(key) });
  return response.data;
};

export default apiClient;
