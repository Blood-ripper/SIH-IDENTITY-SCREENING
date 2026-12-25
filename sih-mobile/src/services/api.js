import axios from 'axios';

/**
 * Backend base URL.
 *
 * Set VITE_API_BASE_URL at build time to point the deployed frontend at the
 * deployed backend (e.g. https://sih-identity-api.onrender.com). When it is
 * not set we fall back to a local backend, which is what `npm run dev` wants.
 */
const API_BASE_URL =
  import.meta.env?.VITE_API_BASE_URL?.replace(/\/+$/, '') || 'http://127.0.0.1:5000';

export const apiBaseUrl = API_BASE_URL;

const apiClient = axios.create({
  baseURL: API_BASE_URL,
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
