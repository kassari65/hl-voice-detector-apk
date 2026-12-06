import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Animated,
  Easing,
  Image,
  Platform,
  Pressable,
  SafeAreaView,
  ScrollView,
  StatusBar,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import {
  RecordingPresets,
  requestRecordingPermissionsAsync,
  setAudioModeAsync,
  useAudioRecorder,
  useAudioRecorderState,
} from 'expo-audio';
import * as DocumentPicker from 'expo-document-picker';

// Link HTTPS cố định của Hugging Face Space
const API_URL = 'https://uwscarlett-hl-voice-detector.hf.space';

const HL_LOGO = require('./assets/logo_hl_master.png');

const STAGE_SIZE = 368;
const STAGE_CENTER = STAGE_SIZE / 2; // 184
const BTN_SIZE = 164;
const BTN_RADIUS = BTN_SIZE / 2; // 82

// 3 tầng đĩa tròn bán trong suốt đồng tâm chuẩn Shazam (vẽ từ ngoài vào trong)
const HALO_DISCS = [
  { radius: 180, alpha: 0.12, idleAlpha: 0.035, delay: 340, pulseMax: 1.05, voiceBoost: 0.11 },
  { radius: 146, alpha: 0.20, idleAlpha: 0.055, delay: 170, pulseMax: 1.06, voiceBoost: 0.09 },
  { radius: 112, alpha: 0.28, idleAlpha: 0.075, delay: 0,   pulseMax: 1.07, voiceBoost: 0.07 },
];

// 2 vòng sóng mảnh lan tỏa rộng ra sát viền màn hình giống Shazam
const OUTER_WAVES = [
  { baseRadius: 108, delay: 0, duration: 2400 },
  { baseRadius: 108, delay: 1200, duration: 2400 },
];

const LABEL_META = {
  ai: {
    badge: 'PHÁT HIỆN: GIỌNG AI (DEEPFAKE)',
    color: '#fb7185',
    badgeBg: 'rgba(244, 63, 94, 0.18)',
    badgeBorder: 'rgba(244, 63, 94, 0.38)',
    defaultTitle: 'Wav2Vec2-XLS-R + AASIST (v3)',
    defaultDesc: 'Phát hiện dấu vết tổng hợp nơ-ron / vocoder trong tín hiệu giọng nói.',
  },
  real: {
    badge: 'XÁC THỰC: GIỌNG NGƯỜI THẬT (REAL)',
    color: '#34d399',
    badgeBg: 'rgba(16, 185, 129, 0.18)',
    badgeBorder: 'rgba(16, 185, 129, 0.38)',
    defaultTitle: 'Wav2Vec2-XLS-R + AASIST (v3)',
    defaultDesc: 'Đặc trưng phổ âm học tự nhiên, không ghi nhận bất thường tổng hợp AI.',
  },
  uncertain: {
    badge: 'CẢNH BÁO: KHÔNG CHẮC CHẮN',
    color: '#fbbf24',
    badgeBg: 'rgba(245, 158, 11, 0.18)',
    badgeBorder: 'rgba(245, 158, 11, 0.38)',
    defaultTitle: 'Wav2Vec2-XLS-R + AASIST (v3)',
    defaultDesc: 'Âm thanh quá ngắn, nhiều tạp âm hoặc nằm sát ngưỡng phân loại. Hãy thử thu lại rõ hơn.',
  },
};

function normalizeLabel(rawLabel) {
  const key = String(rawLabel || '').toLowerCase();
  if (key === 'ai' || key === 'ai_deepfake' || key === 'fake') return 'ai';
  if (key === 'real' || key === 'human_real' || key === 'human') return 'real';
  return 'uncertain';
}

function formatDuration(ms) {
  const totalSec = Math.max(0, Math.floor((ms || 0) / 1000));
  const mins = String(Math.floor(totalSec / 60)).padStart(2, '0');
  const secs = String(totalSec % 60).padStart(2, '0');
  return `${mins}:${secs}`;
}

function inferAudioExt(rawName, uri, mimeType) {
  const fromName = String(rawName || '').trim().match(/\.([a-zA-Z0-9]{2,5})$/);
  if (fromName) return fromName[1].toLowerCase();
  const cleanUri = String(uri || '').split(/[?#]/)[0];
  const fromUri = cleanUri.match(/\.([a-zA-Z0-9]{2,5})$/);
  if (fromUri) return fromUri[1].toLowerCase();
  const mime = String(mimeType || '').toLowerCase();
  if (mime.includes('wav')) return 'wav';
  if (mime.includes('mpeg') || mime.includes('mp3')) return 'mp3';
  if (mime.includes('ogg') || mime.includes('opus')) return 'ogg';
  if (mime.includes('flac')) return 'flac';
  if (mime.includes('aac')) return 'aac';
  if (mime.includes('webm')) return 'webm';
  return 'm4a';
}

function sanitizeAudioFilename(rawName, uri, mimeType) {
  const ext = inferAudioExt(rawName, uri, mimeType);
  const stem = String(rawName || '')
    .trim()
    .replace(/\.[^.]+$/, '')
    .replace(/[^a-zA-Z0-9_-]+/g, '_')
    .replace(/^_+|_+$/g, '')
    .slice(0, 48);
  return `${stem || 'audio'}.${ext}`;
}

function readFileBytesViaXhr(uri) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.onload = () => {
      const blob = xhr.response;
      if (!blob) {
        reject(new Error('Không đọc được dữ liệu file âm thanh từ thiết bị.'));
        return;
      }
      const reader = new FileReader();
      reader.onload = () => {
        try {
          const buf = reader.result;
          if (buf instanceof ArrayBuffer) {
            resolve(new Uint8Array(buf));
          } else {
            reject(new Error('Dữ liệu âm thanh đọc về không hợp lệ.'));
          }
        } finally {
          if (typeof blob.close === 'function') blob.close();
        }
      };
      reader.onerror = () => {
        if (typeof blob.close === 'function') blob.close();
        reject(new Error('Không thể giải mã nội dung file âm thanh.'));
      };
      reader.readAsArrayBuffer(blob);
    };
    xhr.onerror = () => reject(new Error('Lỗi đọc file âm thanh từ thiết bị.'));
    xhr.responseType = 'blob';
    xhr.open('GET', uri, true);
    xhr.send(null);
  });
}

async function createUploadFilePart(uri, name, type) {
  const rawUri = String(uri || '').trim();
  if (!rawUri) {
    throw new Error('Đường dẫn file âm thanh không hợp lệ.');
  }
  const normalizedUri = rawUri.startsWith('/') ? `file://${rawUri}` : rawUri;
  const safeName = sanitizeAudioFilename(name, normalizedUri, type);
  const safeType = type || 'audio/mp4';

  let bytes = null;

  // Nhánh chính: đọc trực tiếp byte file:// qua Expo Fetch (tốc độ cao, không qua base64)
  if (normalizedUri.startsWith('file://')) {
    try {
      const localRes = await fetch(normalizedUri);
      if (localRes.ok) {
        bytes = new Uint8Array(await localRes.arrayBuffer());
      }
    } catch {
      // Tự động rơi xuống nhánh dự phòng XHR bên dưới
    }
  }

  // Nhánh dự phòng: hỗ trợ cả content:// và đường dẫn có ký tự đặc biệt trên Android
  if (!bytes) {
    bytes = await readFileBytesViaXhr(normalizedUri);
  }

  if (!bytes || bytes.byteLength === 0) {
    throw new Error('File âm thanh bị rỗng (0 bytes). Hãy thử thu âm hoặc chọn file khác.');
  }

  // Expo SDK 58 WinterCG fetch yêu cầu FormDataPart là Blob hoặc object triển khai .bytes()
  return {
    name: safeName,
    type: safeType,
    bytes: async () => bytes,
  };
}

const ShazamHaloLayers = React.memo(function ShazamHaloLayers({ active, analyzing, levelAnim }) {
  const discAnims = useRef(HALO_DISCS.map(() => new Animated.Value(0))).current;
  const waveAnims = useRef(OUTER_WAVES.map(() => new Animated.Value(0))).current;

  const discScales = useMemo(
    () =>
      HALO_DISCS.map((cfg, idx) => {
        const pulseScale = discAnims[idx].interpolate({
          inputRange: [0, 1],
          outputRange: [1.0, cfg.pulseMax],
        });
        const voiceScale = levelAnim.interpolate({
          inputRange: [0, 1],
          outputRange: [1.0, 1 + cfg.voiceBoost],
        });
        return Animated.multiply(pulseScale, voiceScale);
      }),
    [discAnims, levelAnim]
  );

  const waveTransforms = useMemo(
    () =>
      OUTER_WAVES.map((_, idx) => ({
        scale: waveAnims[idx].interpolate({
          inputRange: [0, 1],
          outputRange: [1.0, 3.45],
        }),
        opacity: waveAnims[idx].interpolate({
          inputRange: [0, 0.14, 0.65, 1],
          outputRange: [0, 0.34, 0.16, 0],
        }),
      })),
    [waveAnims]
  );

  useEffect(() => {
    if (!active && !analyzing) {
      discAnims.forEach((a) => a.setValue(0));
      waveAnims.forEach((a) => a.setValue(0));
      return;
    }

    const discLoops = discAnims.map((anim, idx) => {
      anim.setValue(0);
      const halfDur = analyzing ? 1250 : 950;
      return Animated.sequence([
        Animated.delay(HALO_DISCS[idx].delay),
        Animated.loop(
          Animated.sequence([
            Animated.timing(anim, {
              toValue: 1,
              duration: halfDur,
              easing: Easing.inOut(Easing.sin),
              useNativeDriver: true,
            }),
            Animated.timing(anim, {
              toValue: 0,
              duration: halfDur,
              easing: Easing.inOut(Easing.sin),
              useNativeDriver: true,
            }),
          ])
        ),
      ]);
    });

    const waveLoops = waveAnims.map((anim, idx) => {
      anim.setValue(0);
      return Animated.sequence([
        Animated.delay(OUTER_WAVES[idx].delay),
        Animated.loop(
          Animated.timing(anim, {
            toValue: 1,
            duration: analyzing ? 2800 : OUTER_WAVES[idx].duration,
            easing: Easing.out(Easing.cubic),
            useNativeDriver: true,
          })
        ),
      ]);
    });

    discLoops.forEach((l) => l.start());
    waveLoops.forEach((l) => l.start());
    return () => {
      discLoops.forEach((l) => l.stop());
      waveLoops.forEach((l) => l.stop());
    };
  }, [active, analyzing, discAnims, waveAnims]);

  const isLive = active || analyzing;
  const baseRgb = analyzing ? '34, 211, 238' : '255, 255, 255';

  return (
    <>
      {/* 2 vòng sóng mảnh lan tỏa rộng ra sát viền màn hình */}
      {isLive &&
        OUTER_WAVES.map((w, idx) => (
          <Animated.View
            key={`wave-${idx}`}
            pointerEvents="none"
            style={{
              position: 'absolute',
              width: w.baseRadius * 2,
              height: w.baseRadius * 2,
              borderRadius: w.baseRadius,
              left: STAGE_CENTER - w.baseRadius,
              top: STAGE_CENTER - w.baseRadius,
              borderWidth: 1.5,
              borderColor: `rgb(${baseRgb})`,
              opacity: waveTransforms[idx].opacity,
              transform: [{ scale: waveTransforms[idx].scale }],
            }}
          />
        ))}

      {/* 3 tầng đĩa đặc bán trong suốt đồng tâm chuẩn Shazam */}
      {HALO_DISCS.map((cfg, idx) => {
        const fillAlpha = isLive ? cfg.alpha : cfg.idleAlpha;
        return (
          <Animated.View
            key={`disc-${idx}`}
            pointerEvents="none"
            style={{
              position: 'absolute',
              width: cfg.radius * 2,
              height: cfg.radius * 2,
              borderRadius: cfg.radius,
              left: STAGE_CENTER - cfg.radius,
              top: STAGE_CENTER - cfg.radius,
              backgroundColor: `rgba(${baseRgb}, ${fillAlpha})`,
              transform: [{ scale: discScales[idx] }],
            }}
          />
        );
      })}
    </>
  );
});

const ShazamSoundBars = React.memo(function ShazamSoundBars({ active, analyzing, levelAnim }) {
  const barAnims = useRef([
    new Animated.Value(0.45),
    new Animated.Value(0.8),
    new Animated.Value(0.45),
  ]).current;

  const barScales = useMemo(() => {
    const voiceBoost = levelAnim.interpolate({
      inputRange: [0, 1],
      outputRange: [0.82, 1.32],
    });
    return barAnims.map((anim) => Animated.multiply(anim, voiceBoost));
  }, [barAnims, levelAnim]);

  useEffect(() => {
    if (!active && !analyzing) {
      barAnims.forEach((a) => a.setValue(0.45));
      return;
    }

    const delays = [0, 140, 280];
    const loops = barAnims.map((anim, idx) =>
      Animated.sequence([
        Animated.delay(delays[idx]),
        Animated.loop(
          Animated.sequence([
            Animated.timing(anim, {
              toValue: 1,
              duration: analyzing ? 520 : 320,
              easing: Easing.inOut(Easing.sin),
              useNativeDriver: true,
            }),
            Animated.timing(anim, {
              toValue: 0.38,
              duration: analyzing ? 520 : 320,
              easing: Easing.inOut(Easing.sin),
              useNativeDriver: true,
            }),
          ])
        ),
      ])
    );

    loops.forEach((l) => l.start());
    return () => loops.forEach((l) => l.stop());
  }, [active, analyzing, barAnims]);

  const visible = active || analyzing;

  return (
    <View style={[s.soundBarsWrap, !visible && s.soundBarsHidden]}>
      {barScales.map((scaleY, idx) => (
        <Animated.View
          key={idx}
          style={[
            s.soundBar,
            analyzing && s.soundBarAnalyzing,
            { transform: [{ scaleY }] },
          ]}
        />
      ))}
    </View>
  );
});

export default function App() {
  const recorder = useAudioRecorder({
    ...RecordingPresets.HIGH_QUALITY,
    isMeteringEnabled: true,
  });
  const recorderState = useAudioRecorderState(recorder, 80);

  const [recording, setRecording] = useState(false);
  const [loading, setLoading] = useState(false);
  const [slowWakeup, setSlowWakeup] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const busyRef = useRef(false);
  const hasRealMeteringRef = useRef(false);
  const simPhaseRef = useRef(0);
  const abortControllerRef = useRef(null);
  const activeRequestIdRef = useRef(0);

  // 100% native driver animations (60fps mượt trên Android)
  const levelAnim = useRef(new Animated.Value(0)).current;
  const pressAnim = useRef(new Animated.Value(1)).current;

  // Đồng bộ mức âm lượng thực từ microphone Android (dBFS -> 0..1)
  useEffect(() => {
    if (!recording) {
      hasRealMeteringRef.current = false;
      Animated.spring(levelAnim, {
        toValue: 0,
        useNativeDriver: true,
        speed: 18,
        bounciness: 4,
      }).start();
      return;
    }

    const db = recorderState?.metering;
    if (typeof db === 'number' && Number.isFinite(db) && db > -155) {
      hasRealMeteringRef.current = true;
      const normalized = Math.max(0.05, Math.min(1, (db + 55) / 47));
      Animated.spring(levelAnim, {
        toValue: normalized,
        useNativeDriver: true,
        speed: 24,
        bounciness: 6,
      }).start();
    }
  }, [recording, recorderState?.metering, levelAnim]);

  // Dự phòng sóng rung mượt nếu phần cứng Android không trả về giá trị metering
  useEffect(() => {
    if (!recording) return;
    const timer = setInterval(() => {
      if (hasRealMeteringRef.current) return;
      simPhaseRef.current += 0.35;
      const p = simPhaseRef.current;
      const fallbackLevel = Math.max(
        0.12,
        Math.min(0.85, Math.sin(p) * 0.32 + Math.sin(p * 2.1) * 0.2 + 0.42)
      );
      Animated.spring(levelAnim, {
        toValue: fallbackLevel,
        useNativeDriver: true,
        speed: 18,
        bounciness: 5,
      }).start();
    }, 100);

    return () => clearInterval(timer);
  }, [recording, levelAnim]);

  // Tự động đánh thức Hugging Face Space ngầm ngay khi mở app để giảm thời gian chờ
  useEffect(() => {
    const cleanUrl = (API_URL || '').trim().replace(/\/+$/, '');
    if (!cleanUrl || cleanUrl.includes('DOI-THANH-LINK')) return;
    fetch(`${cleanUrl}/gradio_api/info`).catch(() => {});
  }, []);

  // Nếu gửi phân tích mất > 8 giây, thông báo rõ server Hugging Face đang đánh thức
  useEffect(() => {
    if (!loading) {
      setSlowWakeup(false);
      return;
    }
    const t = setTimeout(() => setSlowWakeup(true), 8000);
    return () => clearTimeout(t);
  }, [loading]);

  function parseGradioSSE(sseText) {
    const blocks = String(sseText || '').split(/\r?\n\r?\n/);
    let completeData = null;
    let errorMsg = null;

    for (const block of blocks) {
      let evName = '';
      const dataLines = [];
      for (const line of block.split(/\r?\n/)) {
        if (line.startsWith('event:')) evName = line.slice(6).trim();
        else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim());
      }
      const dataStr = dataLines.join('\n');
      if (evName === 'complete' && dataStr) {
        completeData = JSON.parse(dataStr);
      } else if (evName === 'error') {
        if (dataStr && dataStr !== 'null') {
          try {
            const parsedErr = JSON.parse(dataStr);
            errorMsg = parsedErr?.message || parsedErr?.detail || dataStr;
          } catch {
            errorMsg = dataStr;
          }
        } else {
          errorMsg = 'Server trả về lỗi khi phân tích âm thanh.';
        }
      }
    }

    if (errorMsg) {
      if (/quota|zerogpu/i.test(errorMsg)) {
        throw new Error('ZeroGPU tạm hết lượt GPU miễn phí cho IP hiện tại. Hãy thử lại sau ít phút hoặc đổi Wi-Fi/4G.');
      }
      throw new Error(errorMsg);
    }

    if (!completeData) {
      throw new Error('Không nhận được kết quả từ Gradio Space (có thể server đang ngủ, hãy thử bấm lại).');
    }

    if (Array.isArray(completeData)) {
      const obj = completeData.find((x) => x && typeof x === 'object' && 'label' in x);
      return obj || completeData[0];
    }
    return completeData;
  }

  async function uploadViaGradio(cleanUrl, filePart, signal) {
    // Bước 1: Upload file âm thanh lên Gradio 5
    const upForm = new FormData();
    upForm.append('files', filePart);
    const upRes = await fetch(`${cleanUrl}/gradio_api/upload`, {
      method: 'POST',
      body: upForm,
      signal,
    });

    // Nếu không phải Gradio (404), trả null để tự chuyển sang FastAPI /predict
    if (upRes.status === 404) return null;
    if (!upRes.ok) {
      throw new Error(`Lỗi upload file lên Space (HTTP ${upRes.status})`);
    }

    const uploaded = await upRes.json();
    const serverPath = Array.isArray(uploaded) ? uploaded[0] : null;
    if (!serverPath) {
      throw new Error('Space không trả về đường dẫn file sau khi upload.');
    }

    // Bước 2: Gọi endpoint /gradio_api/call/predict (kích hoạt ZeroGPU)
    const callRes = await fetch(`${cleanUrl}/gradio_api/call/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal,
      body: JSON.stringify({
        data: [
          {
            path: serverPath,
            orig_name: filePart.name,
            mime_type: filePart.type,
            meta: { _type: 'gradio.FileData' },
          },
        ],
      }),
    });
    if (!callRes.ok) {
      throw new Error(`Không gọi được API phân tích (HTTP ${callRes.status})`);
    }
    const callJson = await callRes.json();
    const eventId = callJson?.event_id;
    if (!eventId) {
      throw new Error('Không nhận được mã tác vụ (event_id) từ Space.');
    }

    // Bước 3: Đọc kết quả SSE từ Gradio 5
    const sseRes = await fetch(`${cleanUrl}/gradio_api/call/predict/${eventId}`, {
      signal,
    });
    if (!sseRes.ok) {
      throw new Error(`Lỗi nhận kết quả từ Space (HTTP ${sseRes.status})`);
    }
    const sseText = await sseRes.text();
    return parseGradioSSE(sseText);
  }

  async function upload(uri, name, type) {
    const cleanUrl = (API_URL || '').trim().replace(/\/+$/, '');
    if (!cleanUrl || cleanUrl.includes('DOI-THANH-LINK')) {
      setError('Chưa cấu hình API_URL. Hãy dán link HTTPS Hugging Face Space của bạn vào App.js.');
      return;
    }

    const reqId = ++activeRequestIdRef.current;
    const controller = new AbortController();
    abortControllerRef.current = controller;

    setLoading(true);
    setSlowWakeup(false);
    setResult(null);
    setError(null);

    try {
      const filePart = await createUploadFilePart(uri, name, type);
      if (reqId !== activeRequestIdRef.current || controller.signal.aborted) return;

      // Ưu tiên gọi Gradio 5 API (Hugging Face ZeroGPU), tự động dự phòng FastAPI /predict nếu chạy local
      let data = await uploadViaGradio(cleanUrl, filePart, controller.signal);
      if (data === null) {
        const form = new FormData();
        form.append('file', filePart);
        const res = await fetch(`${cleanUrl}/predict`, {
          method: 'POST',
          body: form,
          signal: controller.signal,
        });
        if (!res.ok) {
          let msg = `Server trả về lỗi ${res.status}`;
          const rawText = await res.text().catch(() => '');
          try {
            const parsed = JSON.parse(rawText);
            if (parsed?.detail) msg = String(parsed.detail);
          } catch {
            if (rawText) msg = `Server lỗi ${res.status}: ${rawText.slice(0, 140)}`;
          }
          throw new Error(msg);
        }
        data = await res.json();
      }

      if (reqId === activeRequestIdRef.current && !controller.signal.aborted) {
        setResult(data);
      }
    } catch (e) {
      if (
        reqId !== activeRequestIdRef.current ||
        controller.signal.aborted ||
        e?.name === 'AbortError'
      ) {
        return;
      }
      setError(e?.message || 'Không kết nối được tới server backend');
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
      if (reqId === activeRequestIdRef.current) {
        setLoading(false);
        setSlowWakeup(false);
      }
    }
  }

  async function cancelAction() {
    // Hủy khi đang thu âm -> dừng micro và bỏ qua, KHÔNG gửi phân tích
    if (recording) {
      if (busyRef.current) return;
      busyRef.current = true;
      try {
        await recorder.stop();
      } catch {
        // Bỏ qua nếu recorder đã dừng trước đó
      } finally {
        setRecording(false);
        setError(null);
        busyRef.current = false;
      }
      return;
    }

    // Hủy khi đang gửi/chờ server phân tích -> ngắt request ngay lập tức
    if (loading) {
      activeRequestIdRef.current += 1;
      if (abortControllerRef.current) {
        abortControllerRef.current.abort();
        abortControllerRef.current = null;
      }
      setLoading(false);
      setSlowWakeup(false);
      setError(null);
    }
  }

  async function toggleRecording() {
    if (busyRef.current || loading) return;
    busyRef.current = true;
    setError(null);

    try {
      if (!recording) {
        const perm = await requestRecordingPermissionsAsync();
        if (!perm.granted) {
          setError('Cần cấp quyền micro để thu âm giọng nói.');
          return;
        }
        if (typeof setAudioModeAsync === 'function') {
          await setAudioModeAsync({
            allowsRecording: true,
            playsInSilentMode: true,
          }).catch(() => {});
        }
        setResult(null);
        await recorder.prepareToRecordAsync();
        recorder.record();
        setRecording(true);
      } else {
        await recorder.stop();
        setRecording(false);
        const uri = recorder.uri || recorderState?.url;
        if (uri) {
          await upload(uri, 'recording.m4a', 'audio/m4a');
        } else {
          setError('Không lấy được file ghi âm từ thiết bị.');
        }
      }
    } catch (e) {
      setRecording(false);
      setError(e?.message || 'Không thể khởi động hoặc dừng ghi âm.');
    } finally {
      busyRef.current = false;
    }
  }

  async function pickFile() {
    if (busyRef.current || loading || recording) return;
    setError(null);

    try {
      const picked = await DocumentPicker.getDocumentAsync({
        type: 'audio/*',
        copyToCacheDirectory: true,
      });
      if (picked.canceled || !picked.assets?.length) return;
      const f = picked.assets[0];
      await upload(f.uri, f.name || 'audio.m4a', f.mimeType || 'audio/mpeg');
    } catch (e) {
      setError(e?.message || 'Không thể đọc file âm thanh đã chọn.');
    }
  }

  const combinedBtnScale = useMemo(() => {
    const buttonVoiceScale = levelAnim.interpolate({
      inputRange: [0, 1],
      outputRange: [1, 1.05],
    });
    return Animated.multiply(pressAnim, buttonVoiceScale);
  }, [levelAnim, pressAnim]);

  const labelKey = result ? normalizeLabel(result.label) : null;
  const meta = labelKey ? LABEL_META[labelKey] : null;

  const probAi =
    result && typeof result.prob_ai === 'number'
      ? Math.max(0, Math.min(1, result.prob_ai))
      : result && typeof result.prob_real === 'number'
      ? 1 - Math.max(0, Math.min(1, result.prob_real))
      : null;

  const probReal =
    result && typeof result.prob_real === 'number'
      ? Math.max(0, Math.min(1, result.prob_real))
      : probAi !== null
      ? 1 - probAi
      : null;

  const confidencePct =
    labelKey === 'real' && probReal !== null
      ? (probReal * 100).toFixed(1)
      : labelKey === 'ai' && probAi !== null
      ? (probAi * 100).toFixed(1)
      : probAi !== null && probReal !== null
      ? (Math.max(probAi, probReal) * 100).toFixed(1)
      : null;

  const subStatusText = recording
    ? `Đang lắng nghe (${formatDuration(recorderState?.durationMillis)}) — Sóng rung theo giọng nói`
    : loading
    ? slowWakeup
      ? 'Server Hugging Face đang đánh thức & nạp model (~30–60s lần đầu)...'
      : 'Đang phân tích phổ âm học Wav2Vec2 + AASIST...'
    : result
    ? 'Đã hoàn thành phân tích âm học AI'
    : 'Chạm nút logo để bắt đầu phân tích';

  const actionPromptText = recording
    ? 'CHẠM LẠI ĐỂ DỪNG & PHÂN TÍCH'
    : loading
    ? 'ĐANG KẾT NỐI MÁY CHỦ AI...'
    : result
    ? 'CHẠM LOGO ĐỂ GHI ÂM LẠI'
    : 'CHẠM ĐỂ BẮT ĐẦU GHI ÂM';

  return (
    <SafeAreaView style={s.safe}>
      <StatusBar barStyle="light-content" backgroundColor="#010f12" />

      {/* Thanh trên cùng: Nút Cancel giống Shazam khi đang ghi âm hoặc phân tích */}
      <View style={s.topBar} pointerEvents="box-none">
        {(recording || loading) && (
          <TouchableOpacity
            onPress={cancelAction}
            activeOpacity={0.75}
            style={s.cancelBtn}
            hitSlop={{ top: 10, bottom: 10, left: 10, right: 10 }}
          >
            <Text style={s.cancelIcon}>✕</Text>
            <Text style={s.cancelText}>Cancel</Text>
          </TouchableOpacity>
        )}
      </View>

      <ScrollView
        contentContainerStyle={s.scrollContent}
        bounces={false}
        showsVerticalScrollIndicator={false}
      >
        {/* Header tối giản */}
        <View style={s.header}>
          <Text style={s.title}>Nhận Diện Giọng Người & AI</Text>
          <Text style={s.subtitle}>{subStatusText}</Text>
        </View>

        {/* Vùng trung tâm cố định tọa độ: 3 tầng đĩa Shazam + 2 vòng sóng lan tỏa + Nút HL đồng tâm tuyệt đối */}
        <View style={s.centerStage}>
          <View style={s.stageBox}>
            <ShazamHaloLayers
              active={recording}
              analyzing={loading}
              levelAnim={levelAnim}
            />

            <Animated.View
              style={[
                s.shazamBtnAnchor,
                { transform: [{ scale: combinedBtnScale }] },
              ]}
            >
              <Pressable
                onPress={toggleRecording}
                disabled={loading}
                onPressIn={() =>
                  Animated.timing(pressAnim, {
                    toValue: 0.94,
                    duration: 120,
                    useNativeDriver: true,
                  }).start()
                }
                onPressOut={() =>
                  Animated.spring(pressAnim, {
                    toValue: 1,
                    useNativeDriver: true,
                    speed: 20,
                    bounciness: 6,
                  }).start()
                }
                style={[
                  s.shazamBtn,
                  recording && s.shazamBtnActive,
                  loading && s.shazamBtnLoading,
                ]}
              >
                <Image
                  source={HL_LOGO}
                  style={[s.logoImg, loading && { opacity: 0.3 }]}
                  resizeMode="contain"
                />
                {loading && (
                  <View style={s.loadingOverlay}>
                    <ActivityIndicator size="large" color="#22d3ee" />
                  </View>
                )}
              </Pressable>
            </Animated.View>
          </View>
        </View>

        {/* Footer: 3 vạch sóng Shazam (|||), Thẻ kết quả, Báo lỗi & Chọn file */}
        <View style={s.footer}>
          <ShazamSoundBars
            active={recording}
            analyzing={loading}
            levelAnim={levelAnim}
          />

          {/* Thông báo lỗi */}
          {error && (
            <View style={s.errorBox}>
              <Text style={s.errorText}>{error}</Text>
            </View>
          )}

          {/* Thẻ kết quả Glassmorphic */}
          {result && meta && (
            <View style={s.resultCard}>
              <View style={s.resultTopRow}>
                <View
                  style={[
                    s.resultBadge,
                    {
                      backgroundColor: meta.badgeBg,
                      borderColor: meta.badgeBorder,
                    },
                  ]}
                >
                  <Text style={[s.resultBadgeText, { color: meta.color }]}>
                    {meta.badge}
                  </Text>
                </View>

                {confidencePct !== null && (
                  <Text style={s.confidenceText}>{confidencePct}%</Text>
                )}
              </View>

              <Text style={s.resultModelText}>
                {result.model_name || meta.defaultTitle}
              </Text>
              <Text style={s.resultDescText}>
                {result.explanation || meta.defaultDesc}
              </Text>

              {probAi !== null && probReal !== null && (
                <View style={s.probBlock}>
                  <View style={s.probLabelRow}>
                    <Text style={s.probLabelAi}>
                      AI: {(probAi * 100).toFixed(1)}%
                    </Text>
                    <Text style={s.probLabelReal}>
                      Người thật: {(probReal * 100).toFixed(1)}%
                    </Text>
                  </View>
                  <View style={s.probBarTrack}>
                    <View
                      style={[
                        s.probBarAi,
                        { width: `${Math.round(probAi * 100)}%` },
                      ]}
                    />
                  </View>
                </View>
              )}

              <Text style={s.disclaimerText}>
                Ước lượng của mô hình, không phải kết luận tuyệt đối.
              </Text>
            </View>
          )}

          {/* Dòng hướng dẫn trạng thái */}
          <Text
            style={[
              s.actionText,
              (recording || loading) && s.actionTextActive,
            ]}
          >
            {actionPromptText}
          </Text>

          <Text style={s.micTip}>
            Nói gần micro hoặc chọn file ghi âm để kiểm tra
          </Text>

          {/* Nút phụ: Chọn file âm thanh */}
          <TouchableOpacity
            onPress={pickFile}
            disabled={loading || recording}
            activeOpacity={0.78}
            style={[
              s.uploadBtn,
              (loading || recording) && s.uploadBtnDisabled,
            ]}
          >
            <Text style={s.uploadBtnText}>Chọn file âm thanh (.wav, .mp3, .m4a)</Text>
          </TouchableOpacity>
        </View>
      </ScrollView>
    </SafeAreaView>
  );
}

const s = StyleSheet.create({
  safe: {
    flex: 1,
    backgroundColor: '#010f12',
    paddingTop: Platform.OS === 'android' ? StatusBar.currentHeight || 16 : 0,
    overflow: 'hidden',
  },
  topBar: {
    position: 'absolute',
    top: Platform.OS === 'android' ? (StatusBar.currentHeight || 16) + 8 : 54,
    left: 16,
    zIndex: 30,
    elevation: 24,
  },
  cancelBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 7,
    paddingHorizontal: 15,
    paddingVertical: 8,
    borderRadius: 999,
    backgroundColor: 'rgba(255, 255, 255, 0.14)',
  },
  cancelIcon: {
    color: '#ffffff',
    fontSize: 13,
    fontWeight: '800',
    lineHeight: 16,
  },
  cancelText: {
    color: '#ffffff',
    fontSize: 15,
    fontWeight: '600',
    lineHeight: 18,
  },
  scrollContent: {
    flexGrow: 1,
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingHorizontal: 20,
    paddingTop: 52,
    paddingBottom: 28,
  },
  header: {
    width: '100%',
    alignItems: 'center',
    zIndex: 10,
  },
  title: {
    color: '#ffffff',
    fontSize: 22,
    fontWeight: '700',
    textAlign: 'center',
    letterSpacing: -0.2,
  },
  subtitle: {
    color: '#9ca3af',
    fontSize: 13,
    marginTop: 6,
    textAlign: 'center',
  },
  centerStage: {
    width: '100%',
    alignItems: 'center',
    justifyContent: 'center',
    overflow: 'visible',
    zIndex: 1,
  },
  stageBox: {
    width: STAGE_SIZE,
    height: STAGE_SIZE,
    position: 'relative',
    overflow: 'visible',
  },
  shazamBtnAnchor: {
    position: 'absolute',
    left: STAGE_CENTER - BTN_RADIUS,
    top: STAGE_CENTER - BTN_RADIUS,
    width: BTN_SIZE,
    height: BTN_SIZE,
  },
  shazamBtn: {
    width: BTN_SIZE,
    height: BTN_SIZE,
    borderRadius: BTN_RADIUS,
    backgroundColor: '#333c43',
    borderWidth: 1.8,
    borderColor: 'rgba(255, 255, 255, 0.55)',
    alignItems: 'center',
    justifyContent: 'center',
    shadowColor: '#000000',
    shadowOffset: { width: 0, height: 12 },
    shadowOpacity: 0.75,
    shadowRadius: 20,
    elevation: 16,
    overflow: 'hidden',
  },
  shazamBtnActive: {
    borderColor: 'rgba(255, 255, 255, 0.78)',
  },
  shazamBtnLoading: {
    borderColor: 'rgba(34, 211, 238, 0.75)',
  },
  logoImg: {
    width: 128,
    height: 128,
  },
  loadingOverlay: {
    ...StyleSheet.absoluteFillObject,
    backgroundColor: 'rgba(1, 15, 18, 0.45)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  footer: {
    width: '100%',
    maxWidth: 380,
    alignItems: 'center',
    zIndex: 10,
  },
  soundBarsWrap: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 5,
    height: 26,
    marginBottom: 10,
  },
  soundBarsHidden: {
    opacity: 0,
  },
  soundBar: {
    width: 5,
    height: 20,
    borderRadius: 3,
    backgroundColor: '#ffffff',
  },
  soundBarAnalyzing: {
    backgroundColor: '#22d3ee',
  },
  errorBox: {
    width: '100%',
    paddingHorizontal: 14,
    paddingVertical: 10,
    borderRadius: 14,
    backgroundColor: 'rgba(244, 63, 94, 0.14)',
    borderWidth: 1,
    borderColor: 'rgba(244, 63, 94, 0.35)',
    marginBottom: 14,
  },
  errorText: {
    color: '#fda4af',
    fontSize: 13,
    textAlign: 'center',
    lineHeight: 18,
  },
  resultCard: {
    width: '100%',
    padding: 16,
    borderRadius: 18,
    backgroundColor: 'rgba(255, 255, 255, 0.06)',
    borderWidth: 1,
    borderColor: 'rgba(255, 255, 255, 0.12)',
    marginBottom: 16,
  },
  resultTopRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 8,
  },
  resultBadge: {
    flexShrink: 1,
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 999,
    borderWidth: 1,
  },
  resultBadgeText: {
    fontSize: 11,
    fontWeight: '700',
    letterSpacing: 0.4,
  },
  confidenceText: {
    color: '#e5e7eb',
    fontSize: 13,
    fontWeight: '700',
    fontFamily: Platform.OS === 'android' ? 'monospace' : 'Courier',
  },
  resultModelText: {
    color: '#ffffff',
    fontSize: 14,
    fontWeight: '700',
    marginTop: 10,
  },
  resultDescText: {
    color: '#9ca3af',
    fontSize: 12,
    lineHeight: 18,
    marginTop: 4,
  },
  probBlock: {
    marginTop: 12,
  },
  probLabelRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginBottom: 6,
  },
  probLabelAi: {
    color: '#fb7185',
    fontSize: 11,
    fontWeight: '600',
  },
  probLabelReal: {
    color: '#34d399',
    fontSize: 11,
    fontWeight: '600',
  },
  probBarTrack: {
    width: '100%',
    height: 6,
    borderRadius: 999,
    backgroundColor: 'rgba(52, 211, 153, 0.35)',
    overflow: 'hidden',
  },
  probBarAi: {
    height: '100%',
    backgroundColor: '#fb7185',
    borderRadius: 999,
  },
  disclaimerText: {
    color: '#6b7280',
    fontSize: 11,
    marginTop: 10,
    lineHeight: 15,
  },
  actionText: {
    color: '#d1d5db',
    fontSize: 13,
    fontWeight: '700',
    letterSpacing: 1.4,
    textAlign: 'center',
  },
  actionTextActive: {
    color: '#22d3ee',
  },
  micTip: {
    color: '#6b7280',
    fontSize: 11,
    marginTop: 4,
    textAlign: 'center',
  },
  uploadBtn: {
    marginTop: 16,
    width: '100%',
    paddingVertical: 13,
    paddingHorizontal: 18,
    borderRadius: 14,
    backgroundColor: 'rgba(255, 255, 255, 0.07)',
    borderWidth: 1,
    borderColor: 'rgba(255, 255, 255, 0.16)',
    alignItems: 'center',
  },
  uploadBtnDisabled: {
    opacity: 0.45,
  },
  uploadBtnText: {
    color: '#e5e7eb',
    fontSize: 13,
    fontWeight: '600',
  },
});
