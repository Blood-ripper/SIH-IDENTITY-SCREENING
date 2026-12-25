import React, { useState, useEffect, useCallback, useRef } from 'react';
import {
  StyleSheet,
  Text,
  View,
  TouchableOpacity,
  ScrollView,
  ActivityIndicator,
  TextInput,
} from 'react-native';
import {
  checkHealth,
  verifyIdentity,
  verifyLive,
  checkDocument,
  getLivenessChallenge,
  checkPose,
  downloadReport,
  listSubmissions,
  getStats,
  getWhoami,
  submitDecision,
  getApiBaseUrl,
  setApiBaseUrl,
} from '../services/api';

const DOC_TYPES = ['PASSPORT', 'AADHAAR', 'DRIVING_LICENSE', 'VOTER_ID'];

const DECISION_COLOURS = {
  APPROVED: '#10B981',
  REVIEW: '#F59E0B',
  REJECTED: '#EF4444',
};

const MAX_IMAGE_SIDE = 1600;

// --- camera helpers -------------------------------------------------------
// A PC can expose cameras that look present but are dead: a phone linked through
// "Link to Windows", a virtual webcam with nothing feeding it. getUserMedia may
// hang or return black frames for those, so every attempt is time-limited and
// checked for a real picture, and the next camera is tried automatically.
const CAMERA_OPEN_TIMEOUT_MS = 8000;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const stopStream = (stream) => stream && stream.getTracks().forEach((t) => t.stop());

function withTimeout(promise, ms, onLateValue) {
  return new Promise((resolve, reject) => {
    let settled = false;
    const timer = setTimeout(() => {
      settled = true;
      reject(Object.assign(new Error('camera timed out'), { name: 'TimeoutError' }));
    }, ms);
    promise.then(
      (value) => {
        if (settled) {
          if (onLateValue) onLateValue(value);   // do not leave a stray camera running
          return;
        }
        settled = true;
        clearTimeout(timer);
        resolve(value);
      },
      (err) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        reject(err);
      },
    );
  });
}

function openCameraStream(deviceId) {
  const size = { width: { ideal: 640 }, height: { ideal: 480 } };
  const video = deviceId
    ? { deviceId: { exact: deviceId }, ...size }
    : { facingMode: 'user', ...size };
  return withTimeout(
    navigator.mediaDevices.getUserMedia({ video, audio: false }),
    CAMERA_OPEN_TIMEOUT_MS,
    stopStream,
  );
}

/** True when the video element is showing a real picture, not black. */
async function showsAPicture(video) {
  const end = Date.now() + 4000;
  while (!video.videoWidth && Date.now() < end) await sleep(100);
  if (!video.videoWidth) return false;
  await sleep(600);
  const canvas = document.createElement('canvas');
  canvas.width = 32;
  canvas.height = 24;
  const context = canvas.getContext('2d');
  context.drawImage(video, 0, 0, 32, 24);
  const pixels = context.getImageData(0, 0, 32, 24).data;
  let brightest = 0;
  for (let i = 0; i < pixels.length; i += 4) {
    brightest = Math.max(brightest, pixels[i], pixels[i + 1], pixels[i + 2]);
  }
  return brightest >= 8;
}

const PREFERRED_CAMERA = /integrated|built-?in|internal|facetime|front|user|webcam/i;
const SUSPECT_CAMERA = /phone|link to windows|cross.?device|virtual|obs|droidcam|iriun|epoccam|snap/i;

function cameraRank(device) {
  if (SUSPECT_CAMERA.test(device.label)) return 2;
  if (PREFERRED_CAMERA.test(device.label)) return 0;
  return 1;
}

async function listCameras() {
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    return devices.filter((d) => d.kind === 'videoinput' && d.deviceId);
  } catch {
    return [];
  }
}

function cameraErrorMessage(err) {
  switch (err && err.name) {
    case 'NotAllowedError':
    case 'SecurityError':
      return 'Camera permission is blocked. Allow the camera in the address bar, then press Start camera again.';
    case 'NotFoundError':
    case 'OverconstrainedError':
      return 'No camera was found on this device. Use photo upload instead.';
    case 'NotReadableError':
      return 'The camera is being used by another app. Close it and try again.';
    default:
      return 'No working camera responded. If a phone is linked to this PC as a camera, choose another camera from the list, or use photo upload.';
  }
}

// --- guided head-turn check ----------------------------------------------
const STEP_TIMEOUT_MS = 25000;
const POLL_GAP_MS = 100;

function promptFor(steps, index) {
  const pose = steps[index];
  if (pose === 'RIGHT') return 'Slowly turn your head to your RIGHT  \u2192';
  if (pose === 'LEFT') return '\u2190  Slowly turn your head to your LEFT';
  return index === 0 ? 'Look straight at the camera' : 'Now look straight at the camera again';
}

const bannerStyle = (colour) => ({
  marginTop: 8,
  padding: '8px 10px',
  borderRadius: 6,
  border: `1px solid ${colour}`,
  background: `${colour}22`,
  color: '#F8FAFC',
  fontSize: 12,
  lineHeight: 1.45,
});

/** Tells the person, right after upload, what the system thinks the document is. */
function DocCheckBanner({ check, onSwitch }) {
  if (check.state === 'checking') {
    return (
      <div style={bannerStyle('#F59E0B')}>
        Reading the document... this can take up to a minute on the free server.
      </div>
    );
  }
  if (check.state === 'error') {
    return (
      <div style={bannerStyle('#F59E0B')}>
        {check.message} You can still continue; the server checks it again.
      </div>
    );
  }
  const colour =
    check.status === 'match' ? '#10B981' : check.status === 'mismatch' ? '#EF4444' : '#F59E0B';
  const icon = check.status === 'match' ? '\u2713' : check.status === 'mismatch' ? '\u2717' : '!';
  return (
    <div style={bannerStyle(colour)}>
      <b>{icon} {check.message}</b>
      {check.status === 'mismatch' && (
        <div style={{ marginTop: 4 }}>
          This document cannot be used for the selected type.{' '}
          <button
            type="button"
            onClick={() => onSwitch(check.detected)}
            style={{ cursor: 'pointer', marginRight: 6 }}
          >
            Switch to {String(check.detected).replace(/_/g, ' ')}
          </button>
          or upload the correct document.
        </div>
      )}
      {check.status === 'unconfirmed' && (
        <div style={{ marginTop: 4 }}>
          You can still continue; an officer will review it instead of approving it automatically.
        </div>
      )}
      {check.face_on_document === false && (
        <div style={{ marginTop: 4 }}>No face photo was found on this document.</div>
      )}
      {(check.hints || []).map((hint) => (
        <div key={hint} style={{ marginTop: 4, color: '#FCD34D' }}>{hint}</div>
      ))}
    </div>
  );
}

/** Shrink a photo in the browser: two phone photos would exceed the API limit. */
async function readImage(file) {
  const bitmap = await createImageBitmap(file);
  const scale = Math.min(1, MAX_IMAGE_SIDE / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement('canvas');
  canvas.width = Math.round(bitmap.width * scale);
  canvas.height = Math.round(bitmap.height * scale);
  const context = canvas.getContext('2d');
  context.fillStyle = '#fff';
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close();
  return canvas.toDataURL('image/jpeg', 0.92);
}

export default function ScreeningScreen() {
  const [activeTab, setActiveTab] = useState('VERIFY');

  const [serverStatus, setServerStatus] = useState('CHECKING');
  const [capabilities, setCapabilities] = useState(null);
  const [storageInfo, setStorageInfo] = useState(null);   // where the log is kept
  const [whoami, setWhoami] = useState(null);               // who the officer key belongs to

  // Which backend the page talks to. Editable on the live site and saved in the
  // browser, so one deployed build can be pointed at any API without rebuilding.
  const [apiUrl, setApiUrl] = useState(getApiBaseUrl());
  const [apiUrlDraft, setApiUrlDraft] = useState(getApiBaseUrl());

  const [docType, setDocType] = useState('PASSPORT');
  const [docBase64, setDocBase64] = useState(null);
  const [selfieBase64, setSelfieBase64] = useState(null);

  // Real-time (camera) selfie capture with an active head-turn liveness check.
  const [selfieMode, setSelfieMode] = useState('upload'); // 'upload' | 'live'
  const [cameraOn, setCameraOn] = useState(false);
  const [liveStatus, setLiveStatus] = useState('idle'); // idle|ready|capturing|done|error
  const [liveCapture, setLiveCapture] = useState(null);   // {frames, frameSteps, challenge}
  const [livePreview, setLivePreview] = useState(null);
  const [challengeSteps, setChallengeSteps] = useState([]);
  const [stepIndex, setStepIndex] = useState(0);
  const [stepsDone, setStepsDone] = useState([]);
  const [poseInfo, setPoseInfo] = useState(null);           // {rel, note} while guiding
  const [docCheck, setDocCheck] = useState(null);           // result of the instant check
  const [reportBusy, setReportBusy] = useState(false);
  const [cameras, setCameras] = useState([]);   // [{id, label}] once permission is granted
  const [cameraId, setCameraId] = useState('');
  const videoElRef = useRef(null);
  const streamRef = useRef(null);
  const captureRun = useRef(0);   // bumped to cancel a guided capture in progress

  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const [submissions, setSubmissions] = useState([]);
  const [stats, setStats] = useState(null);
  const [auditLoading, setAuditLoading] = useState(false);
  const [auditError, setAuditError] = useState(null);

  // Held in memory only, so closing or reloading the page signs the officer out.
  const [apiKey, setApiKey] = useState('');
  const [officerId, setOfficerId] = useState('');
  const [notes, setNotes] = useState('');
  const [deciding, setDeciding] = useState(null);

  const probeBackend = useCallback(async () => {
    setServerStatus('CHECKING');
    setCapabilities(null);
    setStorageInfo(null);
    try {
      const health = await checkHealth();
      setServerStatus(health.status === 'healthy' ? 'ONLINE' : 'UNAVAILABLE');
      setCapabilities(health.capabilities || null);
      setStorageInfo(health.storage || null);
    } catch {
      setServerStatus('OFFLINE');
    }
  }, [apiUrl]);

  useEffect(() => {
    probeBackend();
  }, [probeBackend]);

  const applyApiUrl = () => {
    const applied = setApiBaseUrl(apiUrlDraft);
    setApiUrlDraft(applied);
    setApiUrl(applied);          // triggers probeBackend via its dependency
    setResult(null);
    setSubmissions([]);
    setStats(null);
    setAuditError(null);
  };

  const loadAudit = useCallback(async () => {
    setAuditLoading(true);
    setAuditError(null);
    try {
      const [rows, summary] = await Promise.all([listSubmissions(apiKey), getStats(apiKey)]);
      setSubmissions(rows);
      setStats(summary);
    } catch (err) {
      setSubmissions([]);
      setStats(null);
      setAuditError(
        err?.response?.status === 401
          ? apiKey
            ? 'That officer key was not accepted.'
            : 'Enter the officer key to open the audit log.'
          : err?.response?.data?.error || err?.message || 'Could not load the audit log',
      );
    } finally {
      setAuditLoading(false);
    }
  }, [apiKey]);

  // Ask the server whose key this is, so the page shows the name instead of
  // asking the officer to type one (and nobody can sign in another's name).
  useEffect(() => {
    if (!apiKey) {
      setWhoami(null);
      return undefined;
    }
    let cancelled = false;
    const timer = setTimeout(async () => {
      try {
        const info = await getWhoami(apiKey);
        if (cancelled) return;
        setWhoami(info);
        if (info.role === 'personal') setOfficerId(info.officer_id);
      } catch {
        if (!cancelled) setWhoami(null);
      }
    }, 400);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [apiKey, apiUrl]);

  const personalKey = whoami?.role === 'personal';
  const sharedReadOnly = whoami?.role === 'shared' && whoami.can_rule === false;

  const handleDecision = async (submissionId, decision) => {
    if (!apiKey) {
      setAuditError('Enter your officer key before ruling on a case.');
      return;
    }
    if (sharedReadOnly) {
      setAuditError('This is the shared read-only key. Rulings need your own officer key.');
      return;
    }
    if (!personalKey && !officerId.trim()) {
      setAuditError('Enter your officer ID before ruling on a case.');
      return;
    }
    setDeciding(submissionId);
    setAuditError(null);
    try {
      await submitDecision(apiKey, submissionId, {
        officerId: personalKey ? whoami.officer_id : officerId.trim(),
        decision,
        notes: notes.trim(),
      });
      setNotes('');
      await loadAudit();
    } catch (err) {
      setAuditError(
        err?.response?.data?.error || err?.message || 'The ruling could not be recorded',
      );
    } finally {
      setDeciding(null);
    }
  };

  const handleFileUpload = async (event, setter) => {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    setError(null);
    setResult(null);
    try {
      setter(await readImage(file));
    } catch {
      setter(null);
      setError('This file could not be read as an image. Use a JPG or PNG photo.');
    }
  };

  // --- live camera -------------------------------------------------------
  const stopCamera = useCallback(() => {
    captureRun.current += 1;
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setCameraOn(false);
  }, []);

  // Release the camera if the user navigates away or closes the tab.
  useEffect(() => stopCamera, [stopCamera]);

  // Switching to the audit tab unmounts the video, so the camera must stop too.
  useEffect(() => {
    if (activeTab === 'VERIFY') return;
    stopCamera();
    setLiveStatus((s) => (s === 'done' ? s : 'idle'));
  }, [activeTab, stopCamera]);

  // Try one camera (a specific device, or the browser default when id is null).
  // Returns the live stream, or null with the failure recorded in lastCameraError.
  const lastCameraError = useRef(null);
  const tryCamera = async (deviceId) => {
    let stream = null;
    try {
      stream = await openCameraStream(deviceId);
      const video = videoElRef.current;
      if (!video) throw new Error('video element missing');
      video.srcObject = stream;
      await video.play();
      if (!(await showsAPicture(video))) {
        throw Object.assign(new Error('camera shows no picture'), { name: 'NoPictureError' });
      }
      return stream;
    } catch (err) {
      stopStream(stream);
      lastCameraError.current = err;
      return null;
    }
  };

  const startCamera = async (preferredId = null) => {
    if (liveStatus === 'starting') return;
    stopCamera();
    setError(null);
    setResult(null);
    setLiveCapture(null);
    setLivePreview(null);
    setStepsDone([]);
    setPoseInfo(null);
    setLiveStatus('starting');

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setLiveStatus('error');
      setError('This browser cannot open the camera (it needs HTTPS and a recent browser). Use photo upload instead.');
      return;
    }

    lastCameraError.current = null;
    let stream = await tryCamera(preferredId);

    // The default camera was dead or not what the person wanted: try the others.
    if (!stream && !preferredId) {
      const others = (await listCameras())
        .map((d, i) => ({ d, i }))
        .sort((a, b) => cameraRank(a.d) - cameraRank(b.d) || a.i - b.i)
        .map(({ d }) => d)
        .slice(0, 4);
      for (const device of others) {
        // eslint-disable-next-line no-await-in-loop
        stream = await tryCamera(device.deviceId);
        if (stream) break;
      }
    }

    // Always refresh the list so the person can pick a camera themselves.
    const devices = await listCameras();
    setCameras(devices.map((d, i) => ({ id: d.deviceId, label: d.label || `Camera ${i + 1}` })));

    if (!stream) {
      setLiveStatus('error');
      setError(cameraErrorMessage(lastCameraError.current));
      return;
    }

    streamRef.current = stream;
    const track = stream.getVideoTracks()[0];
    setCameraId((track && track.getSettings().deviceId) || '');
    if (track) {
      // e.g. a linked phone going away mid-session
      track.addEventListener('ended', () => {
        if (streamRef.current !== stream) return;
        stopCamera();
        setLiveStatus('error');
        setError('The camera disconnected. Choose a camera and start again.');
      });
    }
    setCameraOn(true);
    setLiveStatus('ready');
  };

  const captureFrame = (maxWidth = 480) => {
    const v = videoElRef.current;
    if (!v || !v.videoWidth) return null;
    const scale = Math.min(1, maxWidth / v.videoWidth);
    const canvas = document.createElement('canvas');
    canvas.width = Math.round(v.videoWidth * scale);
    canvas.height = Math.round(v.videoHeight * scale);
    canvas.getContext('2d').drawImage(v, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL('image/jpeg', 0.7);
  };

  // Guided capture, like a bank or Google sign-in: look straight, turn one way,
  // look straight, turn the other way. The page polls the server for the head
  // direction of each frame to know when a step is done; the server then checks
  // the whole sequence again for itself before trusting any of it.
  const runGuidedCapture = async () => {
    captureRun.current += 1;
    const run = captureRun.current;
    const cancelled = () => captureRun.current !== run;
    setError(null);
    setResult(null);
    setLiveCapture(null);
    setLivePreview(null);
    setStepsDone([]);
    setPoseInfo(null);
    setLiveStatus('capturing');

    const fail = (message) => {
      if (cancelled()) return;
      setLiveStatus('ready');
      setPoseInfo(null);
      setError(message);
    };

    let challenge;
    try {
      challenge = await getLivenessChallenge();
    } catch (err) {
      fail(err?.response?.data?.error || 'Could not start the liveness check. Is the server reachable?');
      return;
    }
    if (cancelled()) return;

    // Slightly stricter than the server, so a pass here is a pass there.
    const turnNeeded = challenge.turn_threshold * 1.25;
    const centerNeeded = challenge.center_tolerance * 0.7;
    setChallengeSteps(challenge.steps);

    const frames = [];
    const frameSteps = [];
    let baseline = null;
    let failures = 0;

    for (let step = 0; step < challenge.steps.length; step += 1) {
      setStepIndex(step);
      const pose = challenge.steps[step];
      const recent = [];
      const startedAt = Date.now();
      let accepted = null;

      while (!accepted) {
        if (cancelled()) return;
        if (Date.now() - startedAt > STEP_TIMEOUT_MS) {
          fail(
            `Step ${step + 1} (${pose.toLowerCase()}) was not completed in time. ` +
              'Sit in good light, keep your whole face in view, and turn slowly.',
          );
          return;
        }
        const frame = captureFrame();
        if (!frame) {
          // eslint-disable-next-line no-await-in-loop
          await sleep(150);
          continue;
        }
        let info;
        try {
          // eslint-disable-next-line no-await-in-loop
          info = await checkPose(frame);
          failures = 0;
        } catch (err) {
          failures += 1;
          if (failures >= 5) {
            fail('Lost the connection to the server during the check. Please try again.');
            return;
          }
          // eslint-disable-next-line no-await-in-loop
          await sleep(err?.response?.status === 429 ? 1500 : 500);
          continue;
        }
        if (cancelled()) return;

        if (!info.face_found) {
          recent.length = 0;
          setPoseInfo({ note: 'No face found - move into the frame and face the camera' });
        } else if (info.faces > 1) {
          recent.length = 0;
          setPoseInfo({ note: 'Only one person should be in view' });
        } else {
          const note = info.box[2] < 0.18 ? 'Move a little closer' : null;
          if (baseline === null) {
            recent.push({ frame, yaw: info.yaw });
            if (recent.length > 3) recent.shift();
            const spread = Math.max(...recent.map((r) => r.yaw)) - Math.min(...recent.map((r) => r.yaw));
            setPoseInfo({ rel: null, note });
            if (recent.length === 3 && spread <= 0.06) {
              baseline = recent.reduce((sum, r) => sum + r.yaw, 0) / 3;
              accepted = recent.slice();
            }
          } else {
            const rel = info.yaw - baseline;
            const ok =
              pose === 'CENTER'
                ? Math.abs(rel) <= centerNeeded
                : pose === 'RIGHT'
                  ? rel <= -turnNeeded
                  : rel >= turnNeeded;
            recent.push({ frame, ok });
            if (recent.length > 4) recent.shift();
            setPoseInfo({ rel, note });
            const good = recent.filter((r) => r.ok);
            if (good.length >= 3) accepted = good.slice(-3);
          }
        }
        // eslint-disable-next-line no-await-in-loop
        if (!accepted) await sleep(POLL_GAP_MS);
      }

      accepted.forEach((a) => {
        frames.push(a.frame);
        frameSteps.push(step);
      });
      setStepsDone((done) => [...done, step]);
    }

    if (cancelled()) return;
    stopCamera();
    setPoseInfo(null);
    setLivePreview(frames[0] || null);       // a straight-on frame, not a mid-turn one
    setLiveCapture({ frames, frameSteps, challenge: challenge.token });
    setLiveStatus('done');
  };

  const handleReport = async (format) => {
    setReportBusy(true);
    setAuditError(null);
    try {
      await downloadReport(apiKey, format);
    } catch (err) {
      setAuditError(
        err?.response?.status === 401
          ? apiKey
            ? 'That officer key was not accepted.'
            : 'Enter the officer key to download the report.'
          : err?.response?.data?.error || err?.message || 'Could not download the report',
      );
    } finally {
      setReportBusy(false);
    }
  };

  const handleVerification = async () => {
    if (!docBase64) {
      setError('Upload the ID document before running a check.');
      return;
    }
    if (docCheck?.status === 'mismatch') {
      setError(`${docCheck.message} Choose the matching document type or upload the right document.`);
      return;
    }
    if (selfieMode === 'live' ? !liveCapture : !selfieBase64) {
      setError(
        selfieMode === 'live'
          ? 'Complete the live head-turn check before verifying.'
          : 'Upload the selfie before running a check.',
      );
      return;
    }
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      if (selfieMode === 'live') {
        const outcome = await verifyLive(docBase64, liveCapture, docType);
        setResult(outcome);
      } else {
        setResult(await verifyIdentity(docBase64, selfieBase64, docType));
      }
    } catch (err) {
      setError(
        err?.response?.data?.error || err?.message || 'Verification request failed',
      );
    } finally {
      if (selfieMode === 'live') {
        // A challenge works for one attempt only: another try needs a fresh head-turn.
        setLiveCapture(null);
        setLiveStatus('idle');
      }
      setLoading(false);
    }
  };

  // Instant check of the uploaded document against the chosen type.
  useEffect(() => {
    if (!docBase64 || serverStatus !== 'ONLINE') {
      setDocCheck(null);
      return undefined;
    }
    let cancelled = false;
    setDocCheck({ state: 'checking' });
    const timer = setTimeout(async () => {
      try {
        const outcome = await checkDocument(docBase64, docType);
        if (!cancelled) setDocCheck({ state: 'done', ...outcome });
      } catch (err) {
        if (!cancelled) {
          setDocCheck({
            state: 'error',
            message: err?.response?.data?.error || 'Could not check the document just now.',
          });
        }
      }
    }, 300);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [docBase64, docType, serverStatus]);

  const runBlocked = docCheck?.state === 'checking' || docCheck?.status === 'mismatch';

  const statusColour =
    serverStatus === 'ONLINE' ? '#10B981' : serverStatus === 'CHECKING' ? '#F59E0B' : '#EF4444';

  return (
    <ScrollView style={styles.container} contentContainerStyle={styles.content}>
      {/* ------------------------------------------------------- header */}
      <View style={styles.headerBox}>
        <Text style={styles.headerTitle}>AI Identity &amp; Document Screening</Text>
        <Text style={styles.headerSub}>
          SIH26188 &bull; YuNet face detection &bull; SFace 1:1 verification &bull; OCR field masking
        </Text>

        <View style={styles.badgeRow}>
          <View style={[styles.badge, { backgroundColor: `${statusColour}22`, borderColor: statusColour }]}>
            <Text style={[styles.badgeText, { color: statusColour }]}>API {serverStatus}</Text>
          </View>
          {capabilities && (
            <>
              <View style={styles.badge}>
                <Text style={styles.badgeText}>
                  DETECTOR: {String(capabilities.face_detector || '-').toUpperCase()}
                </Text>
              </View>
              <View style={styles.badge}>
                <Text style={styles.badgeText}>
                  MATCHER: {capabilities.face_matcher === 'sface-embeddings' ? 'SFACE' : 'CLASSICAL'}
                </Text>
              </View>
              <View
                style={[
                  styles.badge,
                  !capabilities.ocr && { borderColor: '#F59E0B', backgroundColor: '#F59E0B22' },
                ]}
              >
                <Text style={[styles.badgeText, !capabilities.ocr && { color: '#F59E0B' }]}>
                  OCR: {capabilities.ocr ? 'READY' : 'UNAVAILABLE'}
                </Text>
              </View>
            </>
          )}
        </View>

        <View style={styles.apiUrlRow}>
          <Text style={styles.apiUrlLabel}>Backend API</Text>
          <TextInput
            style={styles.apiUrlInput}
            value={apiUrlDraft}
            onChangeText={setApiUrlDraft}
            onSubmitEditing={applyApiUrl}
            placeholder="https://your-api.onrender.com"
            accessibilityLabel="Backend API URL"
            placeholderTextColor="#64748B"
            autoCapitalize="none"
            autoCorrect={false}
          />
          <TouchableOpacity
            style={[styles.apiUrlButton, apiUrlDraft.trim() === apiUrl && styles.apiUrlButtonMuted]}
            onPress={applyApiUrl}
          >
            <Text style={styles.apiUrlButtonText}>Connect</Text>
          </TouchableOpacity>
        </View>

        {serverStatus === 'OFFLINE' && (
          <Text style={styles.offlineHint}>
            Cannot reach the backend at {apiUrl}. Paste your deployed API URL above and press
            Connect, or run <Text style={styles.mono}>python identity_screening_backend.py</Text>{' '}
            locally.
          </Text>
        )}
        {capabilities && !capabilities.ocr && (
          <Text style={styles.warnHint}>
            Tesseract is not installed on the API host, so ID-number extraction is skipped and
            document scores are capped. Face verification is unaffected.
          </Text>
        )}

        <View style={styles.navRow}>
          <TouchableOpacity
            style={[styles.navBtn, activeTab === 'VERIFY' && styles.navBtnActive]}
            onPress={() => setActiveTab('VERIFY')}
          >
            <Text style={[styles.navBtnText, activeTab === 'VERIFY' && styles.navBtnTextActive]}>
              Ingestion &amp; Verification
            </Text>
          </TouchableOpacity>
          <TouchableOpacity
            style={[styles.navBtn, activeTab === 'AUDIT' && styles.navBtnActive]}
            onPress={() => {
              setActiveTab('AUDIT');
              loadAudit();
            }}
          >
            <Text style={[styles.navBtnText, activeTab === 'AUDIT' && styles.navBtnTextActive]}>
              Officer Audit Log
            </Text>
          </TouchableOpacity>
        </View>
      </View>

      {activeTab === 'VERIFY' ? (
        <>
          {/* ------------------------------------------ document standard */}
          <View style={styles.card}>
            <Text style={styles.sectionTitle}>1. Document Standard</Text>
            <View style={styles.docTypeRow}>
              {DOC_TYPES.map((type) => (
                <TouchableOpacity
                  key={type}
                  style={[styles.typeButton, docType === type && styles.typeButtonActive]}
                  onPress={() => setDocType(type)}
                >
                  <Text style={[styles.typeButtonText, docType === type && styles.typeTextActive]}>
                    {type.replace(/_/g, ' ')}
                  </Text>
                </TouchableOpacity>
              ))}
            </View>
          </View>

          {/* --------------------------------------------------- uploads */}
          <View style={styles.card}>
            <Text style={styles.sectionTitle}>2. Upload Identity Artifacts</Text>
            <View style={styles.uploadRow}>
              <View style={styles.uploadSlot}>
                <Text style={styles.slotLabel}>ID Document ({docType.replace(/_/g, ' ')})</Text>
                {docBase64 ? (
                  <img src={docBase64} alt="Document preview" style={styles.previewImage} />
                ) : (
                  <div style={styles.placeholderBox}>No document chosen</div>
                )}
                <input
                  type="file"
                  accept="image/*"
                  style={styles.fileInput}
                  onChange={(e) => handleFileUpload(e, setDocBase64)}
                />
                {docCheck && <DocCheckBanner check={docCheck} onSwitch={setDocType} />}
              </View>

              <View style={styles.uploadSlot}>
                <View style={styles.slotHeadRow}>
                  <Text style={styles.slotLabel}>Live Selfie</Text>
                  <View style={styles.modeToggle}>
                    {['upload', 'live'].map((m) => (
                      <TouchableOpacity
                        key={m}
                        style={[styles.modeBtn, selfieMode === m && styles.modeBtnActive]}
                        onPress={() => {
                          stopCamera();
                          setLiveStatus('idle');
                          setLiveCapture(null);
                          setLivePreview(null);
                          setSelfieMode(m);
                        }}
                      >
                        <Text
                          style={[styles.modeBtnText, selfieMode === m && styles.modeBtnTextActive]}
                        >
                          {m === 'upload' ? 'Upload' : 'Live camera'}
                        </Text>
                      </TouchableOpacity>
                    ))}
                  </View>
                </View>

                {selfieMode === 'upload' ? (
                  <>
                    {selfieBase64 ? (
                      <img src={selfieBase64} alt="Selfie preview" style={styles.previewImage} />
                    ) : (
                      <div style={styles.placeholderBox}>No selfie chosen</div>
                    )}
                    <input
                      type="file"
                      accept="image/*"
                      capture="user"
                      style={styles.fileInput}
                      onChange={(e) => handleFileUpload(e, setSelfieBase64)}
                    />
                  </>
                ) : (
                  <>
                    <div style={{ ...styles.previewImage, height: 250, position: 'relative', overflow: 'hidden', background: '#05070F' }}>
                      <video
                        ref={videoElRef}
                        playsInline
                        muted
                        style={{
                          width: '100%', height: '100%', objectFit: 'cover',
                          transform: 'scaleX(-1)',
                          display: cameraOn ? 'block' : 'none',
                        }}
                      />
                      {!cameraOn && (livePreview ? (
                        <img src={livePreview} alt="Captured" style={{ ...styles.previewImage, height: 250 }} />
                      ) : (
                        <div style={{ ...styles.placeholderBox, height: 250 }}>Camera off</div>
                      ))}
                      {liveStatus === 'capturing' && challengeSteps.length > 0 && (
                        <>
                          <div style={styles.guidePrompt}>{promptFor(challengeSteps, stepIndex)}</div>
                          {poseInfo?.note && <div style={styles.guideNote}>{poseInfo.note}</div>}
                          {poseInfo?.rel != null && (
                            <div style={styles.poseTrack}>
                              <div
                                style={{
                                  ...styles.poseDot,
                                  left: `${50 - (Math.max(-0.4, Math.min(0.4, poseInfo.rel)) / 0.4) * 50}%`,
                                }}
                              />
                            </div>
                          )}
                        </>
                      )}
                    </div>

                    {challengeSteps.length > 0 && (liveStatus === 'capturing' || liveStatus === 'done') && (
                      <View style={styles.stepRow}>
                        {challengeSteps.map((pose, i) => (
                          <View
                            key={`${pose}-${i}`}
                            style={[
                              styles.stepDot,
                              stepsDone.includes(i) && styles.stepDotDone,
                              liveStatus === 'capturing' && stepIndex === i && !stepsDone.includes(i) && styles.stepDotNow,
                            ]}
                          >
                            <Text style={styles.stepDotText}>
                              {stepsDone.includes(i) ? '\u2713' : i + 1}
                            </Text>
                          </View>
                        ))}
                      </View>
                    )}
                    <Text style={styles.liveHint}>
                      {liveStatus === 'starting'
                        ? 'Opening the camera... allow access if your browser asks.'
                        : liveStatus === 'capturing'
                          ? 'Follow the instruction on the video. Keep your whole face in view.'
                          : liveStatus === 'done'
                            ? 'Head-turn check complete. Ready to verify.'
                            : cameraOn
                              ? 'Centre your face, then start the head-turn check.'
                              : 'Start the camera for a live liveness check.'}
                    </Text>

                    {cameras.length > 1 && liveStatus !== 'capturing' && (
                      <select
                        aria-label="Camera"
                        value={cameraId}
                        onChange={(e) => startCamera(e.target.value)}
                        disabled={liveStatus === 'starting'}
                        style={styles.cameraSelect}
                      >
                        {cameras.map((c) => (
                          <option key={c.id} value={c.id}>{c.label}</option>
                        ))}
                      </select>
                    )}

                    {!cameraOn && liveStatus !== 'capturing' && (
                      <TouchableOpacity
                        style={[styles.liveBtn, liveStatus === 'starting' && styles.runButtonDisabled]}
                        onPress={() => startCamera(cameraId || null)}
                        disabled={liveStatus === 'starting'}
                      >
                        <Text style={styles.liveBtnText}>
                          {liveStatus === 'starting'
                            ? 'Starting camera...'
                            : liveStatus === 'done'
                              ? 'Retake'
                              : 'Start camera'}
                        </Text>
                      </TouchableOpacity>
                    )}
                    {cameraOn && (
                      <TouchableOpacity
                        style={styles.liveBtn}
                        onPress={runGuidedCapture}
                        disabled={liveStatus === 'capturing'}
                      >
                        <Text style={styles.liveBtnText}>Start head-turn check</Text>
                      </TouchableOpacity>
                    )}
                  </>
                )}
              </View>
            </View>

            <TouchableOpacity
              style={[styles.runButton, (loading || runBlocked) && styles.runButtonDisabled]}
              onPress={handleVerification}
              disabled={loading || runBlocked}
            >
              {loading ? (
                <ActivityIndicator color="#070E1E" />
              ) : (
                <Text style={styles.runButtonText}>
                  {docCheck?.status === 'mismatch'
                    ? 'DOCUMENT TYPE DOES NOT MATCH'
                    : 'RUN IDENTITY VERIFICATION'}
                </Text>
              )}
            </TouchableOpacity>
            <Text style={styles.helpText}>
              The document photo and the selfie are compared face-to-face. The images are not
              stored. The scores, the decision, a masked ID number and a numeric face signature
              (used to detect duplicate identities) are.
            </Text>
          </View>

          {error && (
            <View style={styles.errorBox}>
              <Text style={styles.errorText}>{error}</Text>
            </View>
          )}

          {/* ---------------------------------------------------- result */}
          {result && (
            <View
              style={[
                styles.card,
                { borderColor: DECISION_COLOURS[result.decision] || '#253966' },
              ]}
            >
              <View style={styles.decisionRow}>
                <Text style={styles.resultLabel}>SCREENING DECISION</Text>
                <View
                  style={[
                    styles.decisionPill,
                    { backgroundColor: `${DECISION_COLOURS[result.decision]}22`,
                      borderColor: DECISION_COLOURS[result.decision] },
                  ]}
                >
                  <Text
                    style={[styles.decisionPillText, { color: DECISION_COLOURS[result.decision] }]}
                  >
                    {result.decision}
                  </Text>
                </View>
              </View>
              <Text style={styles.confidenceText}>{result.reason}</Text>
              <Text style={styles.metaText}>Submission ID: {result.submission_id}</Text>

              <View style={styles.scoreRow}>
                <ScoreBox label="Document" value={result.metrics?.document_authenticity_score} />
                <ScoreBox label="Liveness" value={result.metrics?.liveness_score} />
                <ScoreBox
                  label="Face Match"
                  value={result.metrics?.face_match_score}
                  highlight
                />
                <ScoreBox label="Overall" value={result.metrics?.overall_score} />
              </View>

              {/* face verification detail */}
              <View style={styles.detailBox}>
                <Text style={styles.detailTitle}>1:1 Face Verification</Text>
                <DetailRow
                  label="Identity verified"
                  value={
                    result.face_verification?.identity_verified === true
                      ? 'YES - same person'
                      : result.face_verification?.identity_verified === false
                      ? 'NO - faces do not match'
                      : 'Not evaluated'
                  }
                  colour={
                    result.face_verification?.identity_verified === true ? '#10B981' : '#EF4444'
                  }
                />
                {result.face_verification?.cosine_similarity !== undefined && (
                  <DetailRow
                    label="Cosine similarity"
                    value={`${result.face_verification.cosine_similarity} (threshold ${result.face_verification.same_identity_threshold})`}
                  />
                )}
                <DetailRow label="Method" value={result.face_verification?.method} />
                {result.face_verification?.document_face_width_px != null && (
                  <DetailRow
                    label="Photo size on ID"
                    value={`${result.face_verification.document_face_width_px} px wide`}
                  />
                )}
                <DetailRow
                  label="Faces found"
                  value={`document: ${result.face_verification?.faces_on_document ?? 0}, selfie: ${
                    result.face_verification?.faces_on_selfie ?? 0
                  }`}
                />
              </View>

              {result.liveness_analysis?.step_results && (
                <View style={styles.detailBox}>
                  <Text style={styles.detailTitle}>Live head-turn challenge</Text>
                  {result.liveness_analysis.step_results.map((r) => (
                    <DetailRow
                      key={r.step}
                      label={`Step ${r.step + 1}: ${r.pose.toLowerCase()}`}
                      value={r.ok ? 'done' : 'not completed'}
                      colour={r.ok ? '#10B981' : '#EF4444'}
                    />
                  ))}
                </View>
              )}

              {/* extracted identifier */}
              <View style={styles.detailBox}>
                <Text style={styles.detailTitle}>Extracted Document Data (masked)</Text>
                <DetailRow
                  label="ID number"
                  value={result.ocr_data?.masked_id_number || 'Not detected'}
                />
                <DetailRow
                  label="Detected type"
                  value={result.ocr_data?.detected_id_type || 'Unrecognised'}
                />
                {result.document_type_check && (
                  <DetailRow
                    label="Document type"
                    value={result.document_type_check.message}
                    colour={result.document_type_check.status === 'match' ? '#10B981' : '#EF4444'}
                  />
                )}
                <DetailRow
                  label="OCR"
                  value={
                    result.ocr_data?.ocr_available
                      ? `${result.ocr_data.words_read} words, confidence ${result.ocr_data.ocr_confidence}%`
                      : result.ocr_data?.note || 'Unavailable'
                  }
                />
              </View>

              {/* checks */}
              <View style={styles.detailBox}>
                <Text style={styles.detailTitle}>Checks</Text>
                {(result.reasoning?.passed_checks || []).map((check) => (
                  <Text key={check} style={styles.checkPass}>PASS &nbsp;{check}</Text>
                ))}
                {(result.reasoning?.failed_checks || []).map((check) => (
                  <Text key={check} style={styles.checkFail}>FAIL &nbsp;{check}</Text>
                ))}
                {(result.reasoning?.warnings || []).map((warning) => (
                  <Text key={warning} style={styles.checkWarn}>WARN &nbsp;{warning}</Text>
                ))}
              </View>
            </View>
          )}
        </>
      ) : (
        /* ------------------------------------------------------ audit tab */
        <View style={styles.card}>
          <View style={styles.auditHeader}>
            <Text style={styles.sectionTitle}>Database Audit Trail</Text>
            <TouchableOpacity onPress={loadAudit}>
              <Text style={styles.refreshText}>{auditLoading ? 'Loading...' : 'Refresh'}</Text>
            </TouchableOpacity>
          </View>

          {capabilities && !capabilities.officer_review ? (
            <Text style={[styles.warnHint, { marginTop: 0, marginBottom: 12 }]}>
              Officer rulings are off, and this log is open to anyone who can reach the API. Set
              OFFICER_API_KEY on the server to fix both.
            </Text>
          ) : (
            <View style={styles.officerRow}>
              <TextInput
                style={styles.input}
                value={apiKey}
                onChangeText={setApiKey}
                onSubmitEditing={loadAudit}
                placeholder="Officer key"
                accessibilityLabel="Officer key"
                placeholderTextColor="#94A3B8"
                secureTextEntry
              />
              <TextInput
                style={[styles.input, personalKey && { opacity: 0.7 }]}
                value={personalKey ? whoami.officer_id : officerId}
                onChangeText={setOfficerId}
                editable={!personalKey}
                placeholder={personalKey ? 'Taken from your key' : 'Your officer ID'}
                accessibilityLabel="Your officer ID"
                placeholderTextColor="#94A3B8"
                maxLength={64}
              />
              <TextInput
                style={[styles.input, { flex: 2 }]}
                value={notes}
                onChangeText={setNotes}
                placeholder="Notes for the next ruling (optional)"
                accessibilityLabel="Notes for the next ruling"
                placeholderTextColor="#94A3B8"
                maxLength={2000}
              />
              <TouchableOpacity style={styles.openButton} onPress={loadAudit}>
                <Text style={styles.runButtonText}>Open log</Text>
              </TouchableOpacity>
            </View>
          )}

          {personalKey ? (
            <Text style={[styles.liveHint, { color: '#10B981' }]}>
              Signed in as {whoami.officer_id}. Every ruling you make is recorded under this name.
            </Text>
          ) : sharedReadOnly ? (
            <Text style={styles.warnHint}>
              This is the shared read-only key: you can view the log and download reports, but
              rulings need your own officer key from the administrator.
            </Text>
          ) : (
            <Text style={styles.liveHint}>
              Officer key: given to you by the administrator (one key per officer). Your officer
              ID is then filled in automatically and written next to every ruling you make.
            </Text>
          )}
          {storageInfo && (
            <Text
              style={
                storageInfo.persistent
                  ? [styles.liveHint, { color: '#10B981' }]
                  : styles.warnHint
              }
            >
              {storageInfo.persistent
                ? 'The log is stored in a database and is kept when the server restarts.'
                : 'This server keeps the log only temporarily: it is lost when the server restarts. Download the report before then, or connect a database.'}
            </Text>
          )}

          <View style={styles.reportRow}>
            <Text style={styles.reportLabel}>Verification log document</Text>
            <TouchableOpacity
              style={[styles.reportBtn, reportBusy && styles.runButtonDisabled]}
              disabled={reportBusy}
              onPress={() => handleReport('html')}
            >
              <Text style={styles.reportBtnText}>Download report (HTML)</Text>
            </TouchableOpacity>
            <TouchableOpacity
              style={[styles.reportBtn, reportBusy && styles.runButtonDisabled]}
              disabled={reportBusy}
              onPress={() => handleReport('csv')}
            >
              <Text style={styles.reportBtnText}>Export log (CSV)</Text>
            </TouchableOpacity>
          </View>

          {auditError && (
            <View style={styles.errorBox}>
              <Text style={styles.errorText}>{auditError}</Text>
            </View>
          )}

          {stats && (
            <View style={styles.statsRow}>
              <StatBox label="Total" value={stats.total_submissions} />
              <StatBox label="Approved" value={stats.effective_decisions?.APPROVED ?? 0} colour="#10B981" />
              <StatBox label="In review" value={stats.effective_decisions?.REVIEW ?? 0} colour="#F59E0B" />
              <StatBox label="Rejected" value={stats.effective_decisions?.REJECTED ?? 0} colour="#EF4444" />
              <StatBox label="Duplicates" value={stats.duplicate_identities_flagged} />
              <StatBox label="Avg score" value={stats.average_overall_score} />
            </View>
          )}

          {auditError && submissions.length === 0 ? null : submissions.length === 0 && !auditLoading ? (
            <Text style={styles.emptyText}>
              No submissions recorded yet. Run a verification to populate the audit trail.
            </Text>
          ) : (
            <div style={{ overflowX: 'auto' }}>
              <table style={styles.table}>
                <thead>
                  <tr style={styles.tableHeadRow}>
                    <th style={styles.th}>ID</th>
                    <th style={styles.th}>Type</th>
                    <th style={styles.th}>Mode</th>
                    <th style={styles.th}>Doc</th>
                    <th style={styles.th}>Live</th>
                    <th style={styles.th}>Face</th>
                    <th style={styles.th}>Overall</th>
                    <th style={styles.th}>Masked ID</th>
                    <th style={styles.th}>Decision</th>
                    <th style={styles.th}>Officer</th>
                    <th style={styles.th}>Timestamp (UTC)</th>
                  </tr>
                </thead>
                <tbody>
                  {submissions.map((row) => (
                    <tr key={row.id} style={styles.tableRow}>
                      <td style={{ ...styles.td, fontFamily: 'monospace' }}>
                        {String(row.id).slice(0, 8)}
                      </td>
                      <td style={styles.td}>{row.document_type}</td>
                      <td style={styles.td}>{row.verification_mode || '-'}</td>
                      <td style={styles.td}>{row.document_score}</td>
                      <td style={styles.td}>{row.liveness_score}</td>
                      <td style={{ ...styles.td, fontWeight: 'bold' }}>
                        {row.face_match_score ?? '-'}
                      </td>
                      <td style={styles.td}>{row.overall_risk_score}</td>
                      <td style={{ ...styles.td, fontFamily: 'monospace' }}>
                        {row.masked_id_number || '-'}
                      </td>
                      <td
                        style={{
                          ...styles.td,
                          fontWeight: 'bold',
                          color: DECISION_COLOURS[row.effective_decision] || '#94A3B8',
                        }}
                      >
                        {row.effective_decision}
                      </td>
                      <td style={styles.td}>
                        {row.final_decision ? (
                          <span title={row.review_notes || undefined}>
                            {row.reviewed_by} (system: {row.decision})
                          </span>
                        ) : row.decision === 'REVIEW' && capabilities?.officer_review ? (
                          <View style={styles.rulingRow}>
                            {['APPROVED', 'REJECTED'].map((ruling) => (
                              <TouchableOpacity
                                key={ruling}
                                disabled={deciding !== null}
                                onPress={() => handleDecision(row.id, ruling)}
                                style={[
                                  styles.rulingButton,
                                  { borderColor: DECISION_COLOURS[ruling] },
                                  deciding !== null && styles.runButtonDisabled,
                                ]}
                              >
                                <Text style={{ color: DECISION_COLOURS[ruling], fontSize: 11, fontWeight: 'bold' }}>
                                  {ruling === 'APPROVED' ? 'Approve' : 'Reject'}
                                </Text>
                              </TouchableOpacity>
                            ))}
                          </View>
                        ) : (
                          '-'
                        )}
                      </td>
                      <td style={{ ...styles.td, color: '#94A3B8' }}>
                        {row.created_at ? String(row.created_at).replace('T', ' ').slice(0, 19) : '-'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </View>
      )}

      <Text style={styles.footer}>
        Scores are computed from the submitted images. Face detection and matching use pre-trained
        DNNs (YuNet + SFace); liveness and document authenticity are image-forensic heuristics, not
        trained anti-spoofing classifiers.
      </Text>
    </ScrollView>
  );
}

/* ------------------------------------------------------------- subcomponents */

function ScoreBox({ label, value, highlight }) {
  const display = value === undefined || value === null ? '-' : `${value}%`;
  return (
    <View style={styles.scoreBox}>
      <Text style={styles.scoreLabel}>{label}</Text>
      <Text style={[styles.scoreValue, highlight && styles.scoreValueHighlight]}>{display}</Text>
    </View>
  );
}

function StatBox({ label, value, colour }) {
  return (
    <View style={styles.statBox}>
      <Text style={styles.statLabel}>{label}</Text>
      <Text style={[styles.statValue, colour && { color: colour }]}>{value}</Text>
    </View>
  );
}

function DetailRow({ label, value, colour }) {
  return (
    <View style={styles.detailRow}>
      <Text style={styles.detailLabel}>{label}</Text>
      <Text style={[styles.detailValue, colour && { color: colour }]}>{value ?? '-'}</Text>
    </View>
  );
}

/* -------------------------------------------------------------------- styles */

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#070E1E' },
  content: { padding: 16, paddingTop: 30, maxWidth: 1100, width: '100%', marginHorizontal: 'auto' },

  headerBox: { backgroundColor: '#0F1A30', padding: 16, borderRadius: 12, borderWidth: 1, borderColor: '#253966', marginBottom: 14 },
  headerTitle: { color: '#F8FAFC', fontSize: 20, fontWeight: 'bold' },
  headerSub: { color: '#00F5D4', fontSize: 12, marginTop: 4 },
  badgeRow: { flexDirection: 'row', flexWrap: 'wrap', gap: 6, marginTop: 10 },
  badge: { backgroundColor: '#162544', borderWidth: 1, borderColor: '#253966', paddingHorizontal: 8, paddingVertical: 4, borderRadius: 6 },
  badgeText: { color: '#38BDF8', fontSize: 10, fontWeight: 'bold' },
  apiUrlRow: { flexDirection: 'row', alignItems: 'center', flexWrap: 'wrap', gap: 6, marginTop: 10 },
  apiUrlLabel: { color: '#94A3B8', fontSize: 10, fontWeight: 'bold', letterSpacing: 0.5 },
  apiUrlInput: { flex: 1, minWidth: 180, backgroundColor: '#0B132B', color: '#F8FAFC', borderWidth: 1, borderColor: '#253966', borderRadius: 6, paddingHorizontal: 8, paddingVertical: 6, fontSize: 11, fontFamily: 'monospace' },
  apiUrlButton: { backgroundColor: '#38BDF8', borderRadius: 6, paddingHorizontal: 12, paddingVertical: 7 },
  apiUrlButtonMuted: { backgroundColor: '#253966' },
  apiUrlButtonText: { color: '#070E1E', fontSize: 11, fontWeight: 'bold' },
  offlineHint: { color: '#EF4444', fontSize: 11, marginTop: 10, lineHeight: 16 },
  warnHint: { color: '#F59E0B', fontSize: 11, marginTop: 10, lineHeight: 16 },
  mono: { fontFamily: 'monospace' },

  navRow: { flexDirection: 'row', gap: 10, marginTop: 14, borderTopWidth: 1, borderTopColor: '#253966', paddingTop: 10 },
  navBtn: { paddingVertical: 6, paddingHorizontal: 12, borderRadius: 6 },
  navBtnActive: { backgroundColor: '#162544', borderBottomWidth: 2, borderBottomColor: '#00F5D4' },
  navBtnText: { color: '#94A3B8', fontSize: 12, fontWeight: '600' },
  navBtnTextActive: { color: '#00F5D4' },

  card: { backgroundColor: '#0F1A30', borderRadius: 12, padding: 14, borderWidth: 1, borderColor: '#253966', marginBottom: 14 },
  sectionTitle: { color: '#38BDF8', fontSize: 14, fontWeight: 'bold', marginBottom: 12 },

  docTypeRow: { flexDirection: 'row', flexWrap: 'wrap', gap: 6 },
  typeButton: { paddingHorizontal: 10, paddingVertical: 6, borderRadius: 6, backgroundColor: '#162544', borderWidth: 1, borderColor: '#253966' },
  typeButtonActive: { borderColor: '#00F5D4', backgroundColor: '#00F5D422' },
  typeButtonText: { color: '#94A3B8', fontSize: 11, fontWeight: '600' },
  typeTextActive: { color: '#00F5D4' },

  uploadRow: { display: 'flex', flexDirection: 'row', gap: 16, marginBottom: 16, flexWrap: 'wrap' },
  uploadSlot: { flex: 1, minWidth: 220, backgroundColor: '#162544', padding: 12, borderRadius: 8, borderWidth: 1, borderColor: '#253966' },
  slotLabel: { color: '#F8FAFC', fontSize: 12, fontWeight: 'bold', marginBottom: 8 },
  slotHeadRow: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8, flexWrap: 'wrap', gap: 6 },
  modeToggle: { flexDirection: 'row', backgroundColor: '#0B132B', borderRadius: 6, padding: 2, borderWidth: 1, borderColor: '#253966' },
  modeBtn: { paddingHorizontal: 9, paddingVertical: 4, borderRadius: 4 },
  modeBtnActive: { backgroundColor: '#38BDF8' },
  modeBtnText: { color: '#94A3B8', fontSize: 10, fontWeight: 'bold' },
  modeBtnTextActive: { color: '#070E1E' },
  guidePrompt: { position: 'absolute', top: 0, left: 0, right: 0, padding: '8px 10px', background: 'rgba(7,14,30,0.82)', color: '#F8FAFC', fontSize: 15, fontWeight: 'bold', textAlign: 'center' },
  guideNote: { position: 'absolute', top: 42, left: 0, right: 0, padding: '4px 10px', background: 'rgba(245,158,11,0.85)', color: '#070E1E', fontSize: 12, fontWeight: 'bold', textAlign: 'center' },
  poseTrack: { position: 'absolute', bottom: 12, left: '12%', right: '12%', height: 8, borderRadius: 4, background: 'rgba(248,250,252,0.25)' },
  poseDot: { position: 'absolute', top: -4, width: 16, height: 16, marginLeft: -8, borderRadius: 8, background: '#38BDF8', border: '2px solid #F8FAFC' },
  stepRow: { flexDirection: 'row', gap: 8, marginBottom: 8, justifyContent: 'center' },
  stepDot: { width: 26, height: 26, borderRadius: 13, backgroundColor: '#0B132B', borderWidth: 1, borderColor: '#253966', alignItems: 'center', justifyContent: 'center' },
  stepDotDone: { backgroundColor: '#10B981', borderColor: '#10B981' },
  stepDotNow: { borderColor: '#38BDF8', borderWidth: 2 },
  stepDotText: { color: '#F8FAFC', fontSize: 12, fontWeight: 'bold' },
  reportRow: { flexDirection: 'row', alignItems: 'center', flexWrap: 'wrap', gap: 8, marginBottom: 12 },
  reportLabel: { color: '#94A3B8', fontSize: 11, fontWeight: 'bold' },
  reportBtn: { borderWidth: 1, borderColor: '#38BDF8', borderRadius: 6, paddingHorizontal: 10, paddingVertical: 6 },
  reportBtnText: { color: '#38BDF8', fontSize: 11, fontWeight: 'bold' },
  cameraSelect: { width: '100%', marginBottom: 8, padding: '7px 8px', backgroundColor: '#0B132B', color: '#F8FAFC', border: '1px solid #253966', borderRadius: 6, fontSize: 11 },
  liveHint: { color: '#94A3B8', fontSize: 11, marginBottom: 8, lineHeight: 15 },
  liveBtn: { backgroundColor: '#38BDF8', borderRadius: 6, paddingVertical: 9, alignItems: 'center' },
  liveBtnText: { color: '#070E1E', fontSize: 12, fontWeight: 'bold' },
  placeholderBox: { height: 150, backgroundColor: '#0B132B', borderRadius: 6, display: 'flex', alignItems: 'center', justifyContent: 'center', color: '#64748B', fontSize: 12, marginBottom: 10, borderStyle: 'dashed', borderWidth: 1, borderColor: '#253966' },
  previewImage: { width: '100%', height: 150, objectFit: 'contain', borderRadius: 6, marginBottom: 10, backgroundColor: '#0B132B' },
  fileInput: { width: '100%', color: '#94A3B8', fontSize: 11 },

  runButton: { backgroundColor: '#00F5D4', paddingVertical: 14, borderRadius: 8, alignItems: 'center' },
  runButtonDisabled: { opacity: 0.6 },
  runButtonText: { color: '#070E1E', fontSize: 13, fontWeight: 'bold', letterSpacing: 0.5 },
  helpText: { color: '#64748B', fontSize: 11, marginTop: 10, lineHeight: 16 },

  errorBox: { backgroundColor: '#7F1D1D33', borderColor: '#EF4444', borderWidth: 1, borderRadius: 8, padding: 12, marginBottom: 14 },
  errorText: { color: '#EF4444', fontSize: 12 },

  decisionRow: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' },
  resultLabel: { color: '#94A3B8', fontSize: 11, fontWeight: 'bold', letterSpacing: 1 },
  decisionPill: { borderWidth: 1, borderRadius: 999, paddingHorizontal: 12, paddingVertical: 4 },
  decisionPillText: { fontSize: 13, fontWeight: 'bold', letterSpacing: 0.5 },
  confidenceText: { color: '#00F5D4', fontSize: 12, marginTop: 8, lineHeight: 18 },
  metaText: { color: '#64748B', fontSize: 11, marginTop: 4, fontFamily: 'monospace' },

  scoreRow: { flexDirection: 'row', flexWrap: 'wrap', justifyContent: 'space-between', marginTop: 14, gap: 8 },
  scoreBox: { alignItems: 'center', flex: 1, minWidth: 80, backgroundColor: '#162544', borderRadius: 8, paddingVertical: 10, borderWidth: 1, borderColor: '#253966' },
  scoreLabel: { color: '#94A3B8', fontSize: 10, marginBottom: 4 },
  scoreValue: { color: '#F8FAFC', fontSize: 17, fontWeight: 'bold' },
  scoreValueHighlight: { color: '#00F5D4' },

  detailBox: { backgroundColor: '#162544', padding: 12, borderRadius: 8, marginTop: 12, borderWidth: 1, borderColor: '#253966' },
  detailTitle: { color: '#38BDF8', fontSize: 12, fontWeight: 'bold', marginBottom: 8 },
  detailRow: { flexDirection: 'row', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8, marginBottom: 5 },
  detailLabel: { color: '#94A3B8', fontSize: 11 },
  detailValue: { color: '#F8FAFC', fontSize: 11, fontWeight: '600', textAlign: 'right', flexShrink: 1 },

  checkPass: { color: '#10B981', fontSize: 11, marginBottom: 3, fontFamily: 'monospace' },
  checkFail: { color: '#EF4444', fontSize: 11, marginBottom: 3, fontFamily: 'monospace' },
  checkWarn: { color: '#F59E0B', fontSize: 11, marginBottom: 3, fontFamily: 'monospace' },

  officerRow: { flexDirection: 'row', flexWrap: 'wrap', gap: 8, marginBottom: 12 },
  input: { flex: 1, minWidth: 150, backgroundColor: '#0B132B', color: '#F8FAFC', borderWidth: 1, borderColor: '#253966', borderRadius: 6, paddingHorizontal: 10, paddingVertical: 8, fontSize: 12 },
  openButton: { backgroundColor: '#00F5D4', borderRadius: 6, paddingHorizontal: 14, justifyContent: 'center', minHeight: 34 },
  rulingRow: { flexDirection: 'row', gap: 6 },
  rulingButton: { borderWidth: 1, borderRadius: 6, paddingHorizontal: 10, paddingVertical: 5 },

  auditHeader: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 },
  refreshText: { color: '#00F5D4', fontSize: 12, fontWeight: 'bold' },
  statsRow: { flexDirection: 'row', flexWrap: 'wrap', gap: 8, marginBottom: 14 },
  statBox: { flex: 1, minWidth: 80, backgroundColor: '#162544', borderRadius: 8, padding: 10, borderWidth: 1, borderColor: '#253966' },
  statLabel: { color: '#94A3B8', fontSize: 10 },
  statValue: { color: '#F8FAFC', fontSize: 16, fontWeight: 'bold', marginTop: 2 },
  emptyText: { color: '#64748B', fontSize: 12, paddingVertical: 20, textAlign: 'center' },

  table: { width: '100%', borderCollapse: 'collapse', color: '#F8FAFC', fontSize: 11 },
  tableHeadRow: { borderBottom: '1px solid #253966', textAlign: 'left', color: '#38BDF8' },
  tableRow: { borderBottom: '1px solid #162544' },
  th: { padding: '8px 6px', whiteSpace: 'nowrap' },
  td: { padding: '8px 6px', whiteSpace: 'nowrap' },

  footer: { color: '#475569', fontSize: 10, textAlign: 'center', marginTop: 4, marginBottom: 20, lineHeight: 15 },
});
