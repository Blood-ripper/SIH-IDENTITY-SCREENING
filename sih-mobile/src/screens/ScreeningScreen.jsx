import React, { useState, useEffect, useCallback } from 'react';
import {
  StyleSheet,
  Text,
  View,
  TouchableOpacity,
  ScrollView,
  ActivityIndicator,
} from 'react-native';
import {
  checkHealth,
  verifyIdentity,
  listSubmissions,
  getStats,
  apiBaseUrl,
} from '../services/api';

const DOC_TYPES = ['PASSPORT', 'AADHAAR', 'DRIVING_LICENSE', 'VOTER_ID'];

const DECISION_COLOURS = {
  APPROVED: '#10B981',
  REVIEW: '#F59E0B',
  REJECTED: '#EF4444',
};

export default function ScreeningScreen() {
  const [activeTab, setActiveTab] = useState('VERIFY');

  const [serverStatus, setServerStatus] = useState('CHECKING');
  const [capabilities, setCapabilities] = useState(null);

  const [docType, setDocType] = useState('PASSPORT');
  const [docBase64, setDocBase64] = useState(null);
  const [selfieBase64, setSelfieBase64] = useState(null);

  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const [submissions, setSubmissions] = useState([]);
  const [stats, setStats] = useState(null);
  const [auditLoading, setAuditLoading] = useState(false);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const health = await checkHealth();
        if (cancelled) return;
        setServerStatus(health.status === 'healthy' ? 'ONLINE' : 'UNAVAILABLE');
        setCapabilities(health.capabilities || null);
      } catch {
        if (!cancelled) setServerStatus('OFFLINE');
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  const loadAudit = useCallback(async () => {
    setAuditLoading(true);
    try {
      const [rows, summary] = await Promise.all([listSubmissions(100), getStats()]);
      setSubmissions(rows);
      setStats(summary);
    } catch (err) {
      setError(err?.message || 'Could not load the audit trail');
    } finally {
      setAuditLoading(false);
    }
  }, []);

  const handleFileUpload = (event, setter) => {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onloadend = () => setter(reader.result);
    reader.readAsDataURL(file);
  };

  const handleVerification = async () => {
    if (!docBase64 || !selfieBase64) {
      setError('Upload both the ID document and the selfie before running a check.');
      return;
    }
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      setResult(await verifyIdentity(docBase64, selfieBase64, docType));
    } catch (err) {
      setError(
        err?.response?.data?.error || err?.message || 'Verification request failed',
      );
    } finally {
      setLoading(false);
    }
  };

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

        {serverStatus === 'OFFLINE' && (
          <Text style={styles.offlineHint}>
            Cannot reach the backend at {apiBaseUrl}. Start it with{' '}
            <Text style={styles.mono}>python identity_screening_backend.py</Text>, or set
            VITE_API_BASE_URL to the deployed API.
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
              </View>

              <View style={styles.uploadSlot}>
                <Text style={styles.slotLabel}>Live Selfie</Text>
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
              </View>
            </View>

            <TouchableOpacity
              style={[styles.runButton, loading && styles.runButtonDisabled]}
              onPress={handleVerification}
              disabled={loading}
            >
              {loading ? (
                <ActivityIndicator color="#070E1E" />
              ) : (
                <Text style={styles.runButtonText}>RUN IDENTITY VERIFICATION</Text>
              )}
            </TouchableOpacity>
            <Text style={styles.helpText}>
              The document photo and the selfie are compared face-to-face. Nothing is stored except
              the scores, the decision and a masked ID reference.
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
                <DetailRow
                  label="Faces found"
                  value={`document: ${result.face_verification?.faces_on_document ?? 0}, selfie: ${
                    result.face_verification?.faces_on_selfie ?? 0
                  }`}
                />
              </View>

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

          {stats && (
            <View style={styles.statsRow}>
              <StatBox label="Total" value={stats.total_submissions} />
              <StatBox label="Approved" value={stats.decisions?.APPROVED ?? 0} colour="#10B981" />
              <StatBox label="In review" value={stats.decisions?.REVIEW ?? 0} colour="#F59E0B" />
              <StatBox label="Rejected" value={stats.decisions?.REJECTED ?? 0} colour="#EF4444" />
              <StatBox label="Avg score" value={stats.average_overall_score} />
            </View>
          )}

          {submissions.length === 0 && !auditLoading ? (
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
                    <th style={styles.th}>Doc</th>
                    <th style={styles.th}>Live</th>
                    <th style={styles.th}>Face</th>
                    <th style={styles.th}>Overall</th>
                    <th style={styles.th}>Masked ID</th>
                    <th style={styles.th}>Decision</th>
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
                          color: DECISION_COLOURS[row.decision] || '#94A3B8',
                        }}
                      >
                        {row.decision}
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
