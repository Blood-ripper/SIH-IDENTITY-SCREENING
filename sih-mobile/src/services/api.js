import axios from 'axios';

const API_BASE_URL = 'http://127.0.0.1:5000';

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 10000,
  headers: {
    'Content-Type': 'application/json',
  },
});

export const checkHealth = async () => {
  const response = await apiClient.get('/health');
  return response.data;
};

export const verifyIdentity = async (documentBase64, selfieBase64, docType = 'PASSPORT') => {
  const payload = {
    document: {
      type: docType,
      file: documentBase64,
    },
    biometric: {
      selfie: selfieBase64,
    },
  };
  const response = await apiClient.post('/api/v1/verify/identity', payload);
  return response.data;
};

export const getSubmissionDetails = async (submissionId) => {
  const response = await apiClient.get(`/api/v1/submissions/${submissionId}`);
  return response.data;
};

export default apiClient;
