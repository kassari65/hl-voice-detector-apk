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

const WAVE_CONFIGS = [
  { radius: 116, baseOpacity: 0.65, borderWidth: 2.5, delay: 0 },
  { radius: 132, baseOpacity: 0.48, borderWidth: 2.2, delay: 320 },
  { radius: 150, baseOpacity: 0.32, borderWidth: 1.8, delay: 640 },
  { radius: 172, baseOpacity: 0.20, borderWidth: 1.5, delay: 960 },
  { radius: 198, baseOpacity: 0.10, borderWidth: 1.2, delay: 1280 },
  { radius: 228, baseOpacity: 0.04, borderWidth: 1.0, delay: 1600 },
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

function ShazamRippleRings({ active, analyzing, levelAnim }) {
  const ringAnims = useRef(WAVE_CONFIGS.map(() => new Animated.Value(0))).current;

  useEffect(() => {
    if (!active && !analyzing) {
      ringAnims.forEach((a) => a.setValue(0));
      return;
    }

    const loops = ringAnims.map((anim, idx) => {
      anim.setValue(0);
      return Animated.sequence([
        Animated.delay(WAVE_CONFIGS[idx].delay),
        Animated.loop(
          Animated.sequence([
            Animated.timing(anim, {
              toValue: 1,
              duration: analyzing ? 1800 : 1400,
              easing: Easing.inOut(Easing.sin),
              useNativeDriver: true,
            }),
            Animated.timing(anim, {
              toValue: 0,
              duration: analyzing ? 1800 : 1400,
              easing: Easing.inOut(Easing.sin),
              useNativeDriver: true,
            }),
          ])
        ),
      ]);
    });

    loops.forEach((l) => l.start());
    return () => loops.forEach((l) => l.stop());
  }, [active, analyzing, ringAnims]);

  const groupScale = useMemo(
    () =>
      levelAnim.interpolate({
        inputRange: [0, 1],
        outputRange: [1, 1.24],
      }),
    [levelAnim]
  );

  if (!active && !analyzing) {
    return (
      <View style={s.rippleLayer} pointerEvents="none">
        {WAVE_CONFIGS.slice(0, 3).map((cfg, idx) => (
          <View
            key={idx}
            style={[
              s.ringBase,
              {
                width: cfg.radius * 2,
                height: cfg.radius * 2,
                borderRadius: cfg.radius,
                borderWidth: 1,
                borderColor: `rgba(255, 255, 255, ${0.08 - idx * 0.025})`,
              },
            ]}
          />
        ))}
      </View>
    );
  }

  return (
    <Animated.View
      pointerEvents="none"
      style={[
        s.rippleLayer,
        { transform: [{ scale: active ? groupScale : 1 }] },
      ]}
    >
      {WAVE_CONFIGS.map((cfg, idx) => {
        const pulseScale = ringAnims[idx].interpolate({
          inputRange: [0, 1],
          outputRange: [0.97, 1.07 + idx * 0.015],
        });
        const pulseOpacity = ringAnims[idx].interpolate({
          inputRange: [0, 1],
          outputRange: [cfg.baseOpacity * 0.55, Math.min(1, cfg.baseOpacity * 1.15)],
        });
        const ringColor = analyzing ? '#22d3ee' : '#ffffff';

        return (
          <Animated.View
            key={idx}
            style={[
              s.ringBase,
              {
                width: cfg.radius * 2,
                height: cfg.radius * 2,
                borderRadius: cfg.radius,
                borderWidth: cfg.borderWidth,
                borderColor: ringColor,
                opacity: pulseOpacity,
                transform: [{ scale: pulseScale }],
              },
            ]}
          />
        );
      })}
    </Animated.View>
  );
}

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

  // Tách 2 Animated.Value: native driver cho vòng sóng/nút, JS driver cho thanh volume
  const levelAnim = useRef(new Animated.Value(0)).current;
  const barAnim = useRef(new Animated.Value(0)).current;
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
      Animated.timing(barAnim, {
        toValue: 0,
        duration: 150,
        useNativeDriver: false,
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
      Animated.timing(barAnim, {
        toValue: normalized,
        duration: 75,
        useNativeDriver: false,
      }).start();
    }
  }, [recording, recorderState?.metering, levelAnim, barAnim]);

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
      Animated.timing(barAnim, {
        toValue: fallbackLevel,
        duration: 90,
        useNativeDriver: false,
      }).start();
    }, 100);

    return () => clearInterval(timer);
  }, [recording, levelAnim, barAnim]);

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

  async function uploadViaGradio(cleanUrl, filePart) {
    // Bước 1: Upload file âm thanh lên Gradio 5
    const upForm = new FormData();
    upForm.append('files', filePart);
    const upRes = await fetch(`${cleanUrl}/gradio_api/upload`, {
      method: 'POST',
      body: upForm,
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
    const sseRes = await fetch(`${cleanUrl}/gradio_api/call/predict/${eventId}`);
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

    setLoading(true);
    setSlowWakeup(false);
    setResult(null);
    setError(null);

    try {
      const filePart = await createUploadFilePart(uri, name, type);

      // Ưu tiên gọi Gradio 5 API (Hugging Face ZeroGPU), tự động dự phòng FastAPI /predict nếu chạy local
      let data = await uploadViaGradio(cleanUrl, filePart);
      if (data === null) {
        const form = new FormData();
        form.append('file', filePart);
        const res = await fetch(`${cleanUrl}/predict`, {
          method: 'POST',
          body: form,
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

      setResult(data);
    } catch (e) {
      setError(e?.message || 'Không kết nối được tới server backend');
    } finally {
      setLoading(false);
      setSlowWakeup(false);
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
      outputRange: [1, 1.06],
    });
    return Animated.multiply(pressAnim, buttonVoiceScale);
  }, [levelAnim, pressAnim]);

  const barWidth = useMemo(
    () =>
      barAnim.interpolate({
        inputRange: [0, 1],
        outputRange: [0, 196],
      }),
    [barAnim]
  );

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
      <StatusBar barStyle="light-content" backgroundColor="#000d13" />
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

        {/* Vùng trung tâm: 6 viền sóng Shazam + Nút logo HL Master */}
        <View style={s.centerStage}>
          <ShazamRippleRings
            active={recording}
            analyzing={loading}
            levelAnim={levelAnim}
          />

          <Animated.View style={{ transform: [{ scale: combinedBtnScale }] }}>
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

        {/* Footer: Thanh độ lớn âm thanh, Thẻ kết quả, Báo lỗi & Chọn file */}
        <View style={s.footer}>
          {/* Thanh đo độ lớn giọng nói (Loudness Meter) */}
          <View style={[s.meterTrack, !recording && s.meterHidden]}>
            <Animated.View style={[s.meterFill, { width: barWidth }]} />
          </View>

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
    backgroundColor: '#000d13',
    paddingTop: Platform.OS === 'android' ? StatusBar.currentHeight || 16 : 0,
  },
  scrollContent: {
    flexGrow: 1,
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingHorizontal: 20,
    paddingTop: 18,
    paddingBottom: 28,
    overflow: 'hidden',
  },
  header: {
    width: '100%',
    alignItems: 'center',
    paddingTop: 8,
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
    height: 310,
    alignItems: 'center',
    justifyContent: 'center',
    marginVertical: 10,
  },
  rippleLayer: {
    ...StyleSheet.absoluteFillObject,
    alignItems: 'center',
    justifyContent: 'center',
  },
  ringBase: {
    position: 'absolute',
  },
  shazamBtn: {
    width: 208,
    height: 208,
    borderRadius: 104,
    backgroundColor: '#333c45',
    borderWidth: 1.8,
    borderColor: 'rgba(255, 255, 255, 0.45)',
    alignItems: 'center',
    justifyContent: 'center',
    shadowColor: '#000000',
    shadowOffset: { width: 0, height: 15 },
    shadowOpacity: 0.85,
    shadowRadius: 24,
    elevation: 18,
    overflow: 'hidden',
  },
  shazamBtnActive: {
    borderColor: 'rgba(34, 211, 238, 0.85)',
  },
  shazamBtnLoading: {
    borderColor: 'rgba(34, 211, 238, 0.55)',
  },
  logoImg: {
    width: 162,
    height: 162,
  },
  loadingOverlay: {
    ...StyleSheet.absoluteFillObject,
    backgroundColor: 'rgba(0, 13, 19, 0.45)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  footer: {
    width: '100%',
    maxWidth: 380,
    alignItems: 'center',
  },
  meterTrack: {
    width: 196,
    height: 7,
    borderRadius: 999,
    backgroundColor: 'rgba(255, 255, 255, 0.10)',
    overflow: 'hidden',
    marginBottom: 14,
  },
  meterHidden: {
    opacity: 0,
  },
  meterFill: {
    height: '100%',
    borderRadius: 999,
    backgroundColor: '#2dd4bf',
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
