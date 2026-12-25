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

export const verifyLive = async (documentBase64, frames, docType = 'PASSPORT') => {
  const response = await apiClient.post(
    '/api/v1/verify/live',
    { document: { type: docType, file: documentBase64 }, biometric: { frames } },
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

export const getStats = async (key) => {
  const response = await apiClient.get('/api/v1/stats', { headers: withKey(key) });
  return response.data;
};

export default apiClient;
