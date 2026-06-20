import confetti from "canvas-confetti";
import { Hands, HAND_CONNECTIONS, type NormalizedLandmark, type Handedness } from "@mediapipe/hands";
import { drawConnectors, drawLandmarks } from "@mediapipe/drawing_utils";
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
} from "react";

const STATES = {
  WAIT_NUM1: 1,
  WAIT_OP: 2,
  WAIT_NUM2: 3,
  SHOW_RESULT: 4,
} as const;

type AppState = (typeof STATES)[keyof typeof STATES];
type Operator = "+" | "-" | "x" | ":";
type DetectionValue = number | Operator;
type DetectionDisplayValue = DetectionValue | "0" | "?";
type HandColor = "black" | "white";
type HandSide = "left" | "right";
type NumberMode = "double-hand" | "single-hand";
type PracticeMissingField = "num1" | "operator" | "num2";

interface CalculationHistoryItem {
  num1: number;
  operator: Operator;
  num2: number;
  result: string;
}

interface PracticeQuestion {
  answer: DetectionValue;
  answerLabel: string;
  missingField: PracticeMissingField;
  num1: number;
  operator: Operator;
  prompt: string;
  num2: number;
  result: string;
}

interface PracticeStatus {
  isCorrect: boolean;
  message: string;
}

interface VoiceRequest {
  allowFallback?: boolean;
  fallbackText?: string;
  key: string;
}

interface GeminiTtsRequest {
  key: string;
  sessionId: number;
  text: string;
}

interface ConfettiPiece {
  color: string;
  delay: number;
  duration: number;
  id: number;
  left: number;
  rotate: number;
  size: number;
}

interface EquationValues {
  num1: string;
  operator: string;
  num2: string;
  result: string;
}

interface LockButtonState {
  disabled: boolean;
  label: string;
}

interface DetectionSmoothingState {
  candidate: DetectionValue | null;
  candidateFrameCount: number;
  stableValue: DetectionValue | null;
  lastStableAt: number;
}

interface AutoLockState {
  lockedValue: DetectionValue | null;
  startedAt: number;
  value: DetectionValue | null;
}

interface HandSignal {
  bounds: LandmarkBounds;
  commandConfidence: number;
  color: HandColor;
  fingerCount: number;
  inputConfidence: number;
  isActive: boolean;
  isCommandReady: boolean;
  landmarks: NormalizedLandmark[];
  longFingerCount: number;
  orientationConfidence: number;
  palmWidth: number;
  poseConfidence: number;
  side: HandSide;
}

interface LandmarkBounds {
  height: number;
  maxX: number;
  maxY: number;
  minX: number;
  minY: number;
  width: number;
}

interface HandOrientationAnalysis {
  confidence: number;
  palmFacesCamera: boolean;
}

interface FingerOpenAnalysis {
  confidence: number;
  isOpen: boolean;
  openScore: number;
}

interface ThumbOpenAnalysis {
  confidence: number;
  isOpen: boolean;
  openScore: number;
}

interface NumberDetection {
  detail: string;
  mode: NumberMode;
  value: number;
}

const THUMB_OPEN_MIN_ANGLE = 105;
const THUMB_OPEN_WRIST_DISTANCE_RATIO = 0.95;
const THUMB_OPEN_MCP_DISTANCE_RATIO = 1.02;
const THUMB_OPEN_INDEX_SEPARATION_RATIO = 0.48;
const THUMB_OPEN_PALM_SEPARATION_RATIO = 0.62;
const THUMB_OPEN_FIVE_FINGER_INDEX_RATIO = 0.42;
const THUMB_OPEN_FIVE_FINGER_PALM_RATIO = 0.55;
const THUMB_OPEN_THREE_FINGER_INDEX_RATIO = 0.62;
const THUMB_OPEN_THREE_FINGER_PALM_RATIO = 0.75;
const THUMB_FOUR_WHITE_INDEX_RATIO = 0.68;
const THUMB_FOUR_WHITE_PALM_RATIO = 0.78;
const THUMB_FOUR_WHITE_FRONT_DEPTH = -0.01;
const THUMB_FOUR_BLACK_BACK_DEPTH = 0.006;
const THUMB_FOUR_BLACK_PALM_RATIO = 0.84;
const HAND_COLOR_CROSS_WEIGHT = 0.58;
const HAND_COLOR_DEPTH_WEIGHT = 0.28;
const HAND_COLOR_THUMB_WEIGHT = 0.14;
const HAND_COLOR_DEPTH_NORMALIZER = 0.028;
const HAND_COLOR_THUMB_DEPTH_NORMALIZER = 0.022;
const DETECTION_STABLE_FRAME_COUNT = 3;
const DETECTION_LOST_GRACE_MS = 1200;
const AUTO_LOCK_DELAY_MS = 3500;
const INPUT_ACTIVE_CONFIDENCE_THRESHOLD = 0.40;
const INPUT_SINGLE_HAND_CONFIDENCE_THRESHOLD = 0.38;
const INPUT_DOUBLE_HAND_CONFIDENCE_THRESHOLD = 0.42;
const INPUT_OPERATOR_CONFIDENCE_THRESHOLD = 0.48;
const HAND_PRESENTATION_MIN_PALM_WIDTH = 0.015;
const HAND_PRESENTATION_IDEAL_PALM_WIDTH = 0.038;
const HAND_PRESENTATION_MIN_AREA = 0.0008;
const HAND_PRESENTATION_IDEAL_AREA = 0.005;
const HAND_PRESENTATION_MAX_PALM_CENTER_Y = 0.88;
const HAND_PRESENTATION_MAX_BOUND_Y = 0.998;
const HAND_PRESENTATION_SAFE_PALM_CENTER_Y = 0.82;
const HAND_PRESENTATION_MIN_HEIGHT_RATIO = 0.42;
const COMMAND_READY_THRESHOLD = 0.42;
const COMMAND_CENTER_SAFE_MIN_X = 0.05;
const COMMAND_CENTER_SAFE_MAX_X = 0.95;
const COMMAND_CENTER_IDEAL_MIN_X = 0.1;
const COMMAND_CENTER_IDEAL_MAX_X = 0.9;
const COMMAND_CENTER_SAFE_MIN_Y = 0.05;
const COMMAND_CENTER_SAFE_MAX_Y = 0.9;
const COMMAND_CENTER_IDEAL_MIN_Y = 0.1;
const COMMAND_CENTER_IDEAL_MAX_Y = 0.82;
const ORIENTATION_CONFIDENCE_THRESHOLD = 0.14;
const POSE_CONFIDENCE_THRESHOLD = 0.38;

const LONG_FINGER_JOINTS = [
  { mcp: 5, pip: 6, tip: 8 },
  { mcp: 9, pip: 10, tip: 12 },
  { mcp: 13, pip: 14, tip: 16 },
  { mcp: 17, pip: 18, tip: 20 },
] as const;

const createHands = (): Hands => {
  const hands = new Hands({
    locateFile: (file) =>
      `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`,
  });

  hands.setOptions({
    maxNumHands: 2,
    modelComplexity: 1,
    minDetectionConfidence: 0.35,
    minTrackingConfidence: 0.45,
  });

  return hands;
};

const initialEquation: EquationValues = {
  num1: "?",
  operator: "",
  num2: "",
  result: "?",
};

const getRandomItem = <T,>(array: T[]): T => {
  return array[Math.floor(Math.random() * array.length)] as T;
};

const getCalculatedResult = (
  num1: number,
  operator: Operator,
  num2: number,
): string => {
  if (operator === "+") return String(num1 + num2);
  if (operator === "-") return String(num1 - num2);
  if (operator === "x") return String(num1 * num2);
  if (operator === ":") {
    if (num2 === 0) return "Undefined";
    return String(Math.round((num1 / num2) * 100) / 100);
  }
  return "?";
};

const VOICE_ASSET_BASE_PATH = "/assets/voices";
const DEFAULT_GEMINI_TTS_MODEL = "gemini-2.0-flash";
const DEFAULT_GEMINI_TTS_VOICE = "Aoede";
const GEMINI_TTS_ENDPOINT_BASE = "https://generativelanguage.googleapis.com/v1beta/models";
const GEMINI_TTS_SAMPLE_RATE = 24000;

const createPracticeQuestion = (): PracticeQuestion => {
  const operators: Operator[] = ["+", "-", "x", ":"];
  const missingFields: PracticeMissingField[] = ["num1", "operator", "num2"];
  const operator = getRandomItem(operators);
  const missingField = getRandomItem(missingFields);

  let num1 = 0;
  let num2 = 0;

  if (operator === "+") {
    num1 = Math.floor(Math.random() * 61);
    num2 = Math.floor(Math.random() * (101 - num1));
  } else if (operator === "-") {
    num1 = Math.floor(Math.random() * 71) + 20;
    num2 = Math.floor(Math.random() * (num1 + 1));
  } else if (operator === "x") {
    num1 = Math.floor(Math.random() * 10) + 1;
    num2 = Math.floor(Math.random() * 10) + 1;
  } else {
    num2 = Math.floor(Math.random() * 9) + 1;
    const quotient = Math.floor(Math.random() * 10) + 1;
    num1 = quotient * num2;
  }

  const result = getCalculatedResult(num1, operator, num2);
  let prompt = "";
  let answer: DetectionValue;

  if (missingField === "num1") {
    prompt = `? ${operator} ${num2} = ${result}`;
    answer = num1;
  } else if (missingField === "operator") {
    prompt = `${num1} ? ${num2} = ${result}`;
    answer = operator;
  } else {
    prompt = `${num1} ${operator} ? = ${result}`;
    answer = num2;
  }

  return {
    answer,
    answerLabel:
      typeof answer === "number"
        ? getNumberAnnouncement(answer)
        : getOperatorAnnouncement(answer),
    missingField,
    num1,
    num2,
    operator,
    prompt,
    result,
  };
};


const getOperatorAnnouncement = (operator: Operator): string => {
  if (operator === "+") return "ditambah";
  if (operator === "-") return "dikurang";
  if (operator === "x") return "dikali";
  return "dibagi";
};

const getNumberAnnouncement = (value: number): string => {
  if (value < 0) {
    return `minus ${getNumberAnnouncement(Math.abs(value))}`;
  }

  if (value === 0) return "nol";
  if (value === 1) return "satu";
  if (value === 2) return "dua";
  if (value === 3) return "tiga";
  if (value === 4) return "empat";
  if (value === 5) return "lima";
  if (value === 6) return "enam";
  if (value === 7) return "tujuh";
  if (value === 8) return "delapan";
  if (value === 9) return "sembilan";
  if (value === 10) return "sepuluh";
  if (value === 11) return "sebelas";
  if (value < 20) return `${getNumberAnnouncement(value - 10)} belas`;

  if (value < 100) {
    const tens = Math.floor(value / 10);
    const rest = value % 10;

    return rest === 0
      ? `${getNumberAnnouncement(tens)} puluh`
      : `${getNumberAnnouncement(tens)} puluh ${getNumberAnnouncement(rest)}`;
  }

  if (value === 100) return "seratus";
  return String(value);
};

const getPracticePromptAnnouncement = (question: PracticeQuestion): string => {
  if (question.missingField === "num1") {
    return `berapa ${getOperatorAnnouncement(
      question.operator,
    )} ${getNumberAnnouncement(question.num2)} sama dengan ${getNumberAnnouncement(
      Number(question.result),
    )}`;
  }

  if (question.missingField === "operator") {
    return `${getNumberAnnouncement(question.num1)}, operasi apa, ${getNumberAnnouncement(
      question.num2,
    )}, hasilnya ${getNumberAnnouncement(Number(question.result))}`;
  }

  return `${getNumberAnnouncement(question.num1)} ${getOperatorAnnouncement(
    question.operator,
  )} berapa, sama dengan ${getNumberAnnouncement(Number(question.result))}`;
};

const getVoiceKeyForValue = (value: DetectionValue): string => {
  if (typeof value === "number") {
    return `num-${value}`;
  }

  if (value === "+") return "op-plus";
  if (value === "-") return "op-minus";
  if (value === "x") return "op-times";
  return "op-divide";
};

const getDetectionAnnouncement = (value: DetectionValue): string => {
  if (typeof value === "number") {
    return getNumberAnnouncement(value);
  }

  return getOperatorAnnouncement(value);
};

const getEquationAnnouncement = (
  num1: number,
  operator: Operator,
  num2: number,
  result: string,
): string => {
  const parsedResult = Number(result);
  const resultLabel = Number.isFinite(parsedResult)
    ? getNumberAnnouncement(parsedResult)
    : result;

  return `${getNumberAnnouncement(num1)} ${getOperatorAnnouncement(operator)} ${getNumberAnnouncement(num2)} sama dengan ${resultLabel}`;
};

const buildGeminiSpeechPrompt = (text: string): string => {
  return [
    "Bacakan persis teks berikut dalam bahasa Indonesia.",
    "Gunakan suara yang natural, hangat, jelas, ekspresif, dan terasa seperti guru ramah.",
    "Jangan menambahkan kata lain di awal atau akhir.",
    `Teks: ${text}`,
  ].join(" ");
};

const hasGeminiTtsConfigured = (): boolean =>
  Boolean(import.meta.env.VITE_GEMINI_API_KEY?.trim());

const decodeBase64ToBytes = (base64: string): Uint8Array => {
  const binary = window.atob(base64);
  const bytes = new Uint8Array(binary.length);

  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }

  return bytes;
};

const createWaveBlobFromPcm = (
  pcmBytes: Uint8Array,
  sampleRate: number,
): Blob => {
  const headerSize = 44;
  const wavBuffer = new ArrayBuffer(headerSize + pcmBytes.length);
  const view = new DataView(wavBuffer);
  const bytes = new Uint8Array(wavBuffer);

  const writeAscii = (offset: number, value: string) => {
    for (let index = 0; index < value.length; index += 1) {
      view.setUint8(offset + index, value.charCodeAt(index));
    }
  };

  writeAscii(0, "RIFF");
  view.setUint32(4, 36 + pcmBytes.length, true);
  writeAscii(8, "WAVE");
  writeAscii(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeAscii(36, "data");
  view.setUint32(40, pcmBytes.length, true);
  bytes.set(pcmBytes, headerSize);

  return new Blob([wavBuffer], { type: "audio/wav" });
};

const instructionSections = [
  {
    title: "Aturan Angka",
    items: [
      "Mulai dari posisi netral: kedua tangan mengepal.",
      "Angkat tangan ke area tengah kamera saat ingin memberi instruksi.",
      "Tangan yang rebah di bawah kamera dianggap idle dan tidak dibaca.",
      "Satu tangan bisa dipakai untuk angka 0 sampai 10.",
      "Dua tangan dipakai untuk angka dua digit: tangan kiri puluhan, tangan kanan satuan.",
      "Telapak/putih membaca 0 sampai 5 sesuai jumlah jari terbuka.",
      "Punggung/hitam membaca 5 sampai 10 untuk satu tangan atau tangan kiri.",
      "Angka 100 khusus: kiri hitam 5, kanan putih 0.",
    ],
  },
  {
    title: "Urutan Operasi",
    items: [
      "Tampilkan angka pertama dan tahan stabil selama 3.5 detik sampai terkunci otomatis.",
      "Tampilkan operator +, -, x, atau :, lalu tahan stabil 3.5 detik.",
      "Tampilkan angka kedua dan tahan stabil 3.5 detik.",
      "Untuk latihan soal, cukup isi bagian yang hilang lalu tunggu auto lock 3.5 detik.",
      "Hasil muncul otomatis. Tekan RESET untuk keluar dari latihan atau mulai lagi.",
    ],
  },
  {
    title: "Contoh Cepat",
    items: [
      "7: satu tangan hitam 2.",
      "54: kiri 5 sebagai puluhan dan kanan 4 sebagai satuan.",
      "99: kiri hitam 4 dan kanan hitam 4.",
      "100: kiri hitam 5 dan kanan putih 0.",
      "10 + 5: tampilkan 10 selama 3.5 detik, tampilkan + selama 3.5 detik, lalu tampilkan 5 selama 3.5 detik.",
      "Latihan operator: 50 ? 5 = 45, jawab dengan gesture -.",
      "Latihan angka: 50 - ? = 8, jawab dengan gesture 42.",
    ],
  },
];

const getPracticeEquationValues = (
  question: PracticeQuestion,
): EquationValues => {
  return {
    num1: question.missingField === "num1" ? "?" : String(question.num1),
    num2: question.missingField === "num2" ? "?" : String(question.num2),
    operator: question.missingField === "operator" ? "?" : question.operator,
    result: question.result,
  };
};

const getPracticeInstruction = (question: PracticeQuestion): string => {
  if (question.missingField === "operator") {
    return "Lengkapi Operator Yang Hilang!";
  }

  return "Lengkapi Angka Yang Hilang!";
};

const getInstruction = (
  currentState: AppState,
  practiceQuestion: PracticeQuestion | null,
  practiceStatus: PracticeStatus | null,
): string => {
  if (currentState === STATES.SHOW_RESULT && practiceQuestion && practiceStatus) {
    return practiceStatus.isCorrect ? "Horeee! Berhasil!" : "Yah, Belum Tepat!";
  }

  if (practiceQuestion && currentState !== STATES.SHOW_RESULT) {
    return getPracticeInstruction(practiceQuestion);
  }

  switch (currentState) {
    case STATES.WAIT_NUM1:
      return "Tunjukkan Angka Pertama!";
    case STATES.WAIT_OP:
      return "Tunjukkan Operator (+, -, x, :)";
    case STATES.WAIT_NUM2:
      return "Tunjukkan Angka Kedua!";
    case STATES.SHOW_RESULT:
      return "Horeee! Berhasil!";
  }
};

const getDistance = (
  firstPoint: NormalizedLandmark,
  secondPoint: NormalizedLandmark,
): number => {
  return Math.sqrt(
    Math.pow(firstPoint.x - secondPoint.x, 2) +
    Math.pow(firstPoint.y - secondPoint.y, 2),
  );
};

const getAngle = (
  firstPoint: NormalizedLandmark,
  centerPoint: NormalizedLandmark,
  secondPoint: NormalizedLandmark,
): number => {
  const firstVector = {
    x: firstPoint.x - centerPoint.x,
    y: firstPoint.y - centerPoint.y,
  };
  const secondVector = {
    x: secondPoint.x - centerPoint.x,
    y: secondPoint.y - centerPoint.y,
  };
  const firstMagnitude = Math.hypot(firstVector.x, firstVector.y);
  const secondMagnitude = Math.hypot(secondVector.x, secondVector.y);

  if (firstMagnitude === 0 || secondMagnitude === 0) return 0;

  const cosine =
    (firstVector.x * secondVector.x + firstVector.y * secondVector.y) /
    (firstMagnitude * secondMagnitude);
  const safeCosine = Math.min(1, Math.max(-1, cosine));

  return (Math.acos(safeCosine) * 180) / Math.PI;
};

const isThumbOpen = (
  landmarks: NormalizedLandmark[],
  extendedLongFingerCount: number,
): boolean => {
  const thumbAngle = getAngle(landmarks[2], landmarks[3], landmarks[4]);
  const palmWidth = getDistance(landmarks[5], landmarks[17]);

  if (palmWidth === 0) return false;

  const palmCenter = {
    x: (landmarks[0].x + landmarks[5].x + landmarks[17].x) / 3,
    y: (landmarks[0].y + landmarks[5].y + landmarks[17].y) / 3,
    z: 0,
  };
  const thumbTipToWrist = getDistance(landmarks[4], landmarks[0]);
  const thumbIpToWrist = getDistance(landmarks[3], landmarks[0]);
  const thumbMcpToWrist = getDistance(landmarks[2], landmarks[0]);
  const thumbTipToIndexMcp = getDistance(landmarks[4], landmarks[5]);
  const thumbTipToPalmCenter = getDistance(landmarks[4], palmCenter);
  const thumbMcpToPalmCenter = getDistance(landmarks[2], palmCenter);
  const thumbLooksFoldedForThree =
    extendedLongFingerCount === 3 &&
    (thumbTipToIndexMcp < palmWidth * THUMB_OPEN_THREE_FINGER_INDEX_RATIO ||
      thumbTipToPalmCenter < palmWidth * THUMB_OPEN_THREE_FINGER_PALM_RATIO);

  if (thumbLooksFoldedForThree) return false;

  const isStrictlyOpen =
    thumbAngle >= THUMB_OPEN_MIN_ANGLE &&
    thumbTipToWrist > thumbIpToWrist * THUMB_OPEN_WRIST_DISTANCE_RATIO &&
    thumbTipToWrist > thumbMcpToWrist * THUMB_OPEN_MCP_DISTANCE_RATIO &&
    thumbTipToIndexMcp > palmWidth * THUMB_OPEN_INDEX_SEPARATION_RATIO &&
    thumbTipToPalmCenter > palmWidth * THUMB_OPEN_PALM_SEPARATION_RATIO &&
    thumbTipToPalmCenter > thumbMcpToPalmCenter;

  if (isStrictlyOpen) return true;

  return (
    extendedLongFingerCount === 4 &&
    thumbTipToIndexMcp > palmWidth * THUMB_OPEN_FIVE_FINGER_INDEX_RATIO &&
    thumbTipToPalmCenter > palmWidth * THUMB_OPEN_FIVE_FINGER_PALM_RATIO &&
    thumbTipToWrist > thumbIpToWrist
  );
};

const getPalmCenter = (landmarks: NormalizedLandmark[]): NormalizedLandmark => {
  return {
    x: (landmarks[0].x + landmarks[5].x + landmarks[9].x + landmarks[17].x) / 4,
    y: (landmarks[0].y + landmarks[5].y + landmarks[9].y + landmarks[17].y) / 4,
    z: 0,
  };
};

const getAverageLandmarkZ = (
  landmarks: NormalizedLandmark[],
  indices: readonly number[],
): number => {
  const values = indices.map((index) => landmarks[index].z ?? 0);

  return values.reduce((total, value) => total + value, 0) / values.length;
};

const getLandmarkBounds = (landmarks: NormalizedLandmark[]): LandmarkBounds => {
  const xs = landmarks.map((landmark) => landmark.x);
  const ys = landmarks.map((landmark) => landmark.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);

  return {
    height: maxY - minY,
    maxX,
    maxY,
    minX,
    minY,
    width: maxX - minX,
  };
};

const clamp = (value: number, min: number, max: number): number => {
  return Math.min(max, Math.max(min, value));
};

const smoothStep = (edge0: number, edge1: number, value: number): number => {
  if (edge0 === edge1) return value >= edge1 ? 1 : 0;

  const x = clamp((value - edge0) / (edge1 - edge0), 0, 1);

  return x * x * (3 - 2 * x);
};

const getLongFingerOpenAnalysis = (
  landmarks: NormalizedLandmark[],
  finger: (typeof LONG_FINGER_JOINTS)[number],
): FingerOpenAnalysis => {
  const wrist = landmarks[0];
  const palmCenter = getPalmCenter(landmarks);
  const mcp = landmarks[finger.mcp];
  const pip = landmarks[finger.pip];
  const tip = landmarks[finger.tip];
  const fingerAngle = getAngle(mcp, pip, tip);
  const tipToWrist = getDistance(tip, wrist);
  const pipToWrist = getDistance(pip, wrist);
  const mcpToWrist = getDistance(mcp, wrist);
  const tipToPalm = getDistance(tip, palmCenter);
  const pipToPalm = getDistance(pip, palmCenter);

  const clearlyAwayFromWrist =
    tipToWrist > pipToWrist * 1.01 && tipToWrist > mcpToWrist * 1.08;
  const clearlyAwayFromPalm = tipToPalm > pipToPalm * 1.02;
  const pointsUpInNormalPose = tip.y < pip.y && pip.y < mcp.y;
  const angleScore = smoothStep(95, 140, fingerAngle);
  const wristRatioScore = smoothStep(
    0.95,
    1.08,
    tipToWrist / Math.max(pipToWrist, 0.0001),
  );
  const palmRatioScore = smoothStep(
    0.95,
    1.05,
    tipToPalm / Math.max(pipToPalm, 0.0001),
  );
  const directionScore = pointsUpInNormalPose
    ? 1
    : smoothStep(-0.02, 0.05, mcp.y - tip.y);
  const openScore =
    angleScore * 0.34 +
    wristRatioScore * 0.28 +
    palmRatioScore * 0.24 +
    directionScore * 0.14;
  const isOpen =
    openScore >= 0.45 ||
    (clearlyAwayFromWrist && clearlyAwayFromPalm && fingerAngle > 115) ||
    (pointsUpInNormalPose && fingerAngle > 105 && tipToPalm > pipToPalm);
  const confidence = clamp(Math.abs(openScore - 0.45) * 2.3, 0, 1);

  return {
    confidence,
    isOpen,
    openScore,
  };
};

const isLongFingerOpen = (
  landmarks: NormalizedLandmark[],
  finger: (typeof LONG_FINGER_JOINTS)[number],
): boolean => {
  return getLongFingerOpenAnalysis(landmarks, finger).isOpen;
};

const getThumbOpenAnalysis = (
  landmarks: NormalizedLandmark[],
  extendedLongFingerCount: number,
): ThumbOpenAnalysis => {
  const thumbAngle = getAngle(landmarks[2], landmarks[3], landmarks[4]);
  const palmWidthRaw = getDistance(landmarks[5], landmarks[17]);
  const handLength = getDistance(landmarks[0], landmarks[9]);
  const palmWidth = Math.max(palmWidthRaw, handLength * 0.6);

  if (palmWidth === 0) {
    return {
      confidence: 0,
      isOpen: false,
      openScore: 0,
    };
  }

  const palmCenter = {
    x: (landmarks[0].x + landmarks[5].x + landmarks[17].x) / 3,
    y: (landmarks[0].y + landmarks[5].y + landmarks[17].y) / 3,
    z: 0,
  };
  const thumbTipToWrist = getDistance(landmarks[4], landmarks[0]);
  const thumbIpToWrist = getDistance(landmarks[3], landmarks[0]);
  const thumbMcpToWrist = getDistance(landmarks[2], landmarks[0]);
  const thumbTipToIndexMcp = getDistance(landmarks[4], landmarks[5]);
  const thumbTipToPalmCenter = getDistance(landmarks[4], palmCenter);
  const thumbMcpToPalmCenter = getDistance(landmarks[2], palmCenter);
  const thumbLooksFoldedForThree =
    extendedLongFingerCount === 3 &&
    (thumbTipToIndexMcp < palmWidth * THUMB_OPEN_THREE_FINGER_INDEX_RATIO ||
      thumbTipToPalmCenter < palmWidth * THUMB_OPEN_THREE_FINGER_PALM_RATIO);
  const angleScore = smoothStep(95, THUMB_OPEN_MIN_ANGLE + 10, thumbAngle);
  const wristRatioScore = smoothStep(
    0.98,
    THUMB_OPEN_WRIST_DISTANCE_RATIO + 0.06,
    thumbTipToWrist / Math.max(thumbIpToWrist, 0.0001),
  );
  const mcpRatioScore = smoothStep(
    0.98,
    THUMB_OPEN_MCP_DISTANCE_RATIO + 0.08,
    thumbTipToWrist / Math.max(thumbMcpToWrist, 0.0001),
  );
  const indexSeparationScore = smoothStep(
    THUMB_OPEN_INDEX_SEPARATION_RATIO - 0.12,
    THUMB_OPEN_INDEX_SEPARATION_RATIO + 0.1,
    thumbTipToIndexMcp / Math.max(palmWidth, 0.0001),
  );
  const palmSeparationScore = smoothStep(
    THUMB_OPEN_PALM_SEPARATION_RATIO - 0.14,
    THUMB_OPEN_PALM_SEPARATION_RATIO + 0.12,
    thumbTipToPalmCenter / Math.max(palmWidth, 0.0001),
  );
  const openScore =
    angleScore * 0.22 +
    wristRatioScore * 0.24 +
    mcpRatioScore * 0.2 +
    indexSeparationScore * 0.18 +
    palmSeparationScore * 0.16;
  const thumbLooksFoldedInward =
    thumbTipToPalmCenter < thumbMcpToPalmCenter ||
    (thumbTipToPalmCenter < palmWidth * 0.6 &&
      thumbTipToIndexMcp < palmWidth * 0.55);

  const isStrictlyOpen =
    thumbAngle >= THUMB_OPEN_MIN_ANGLE &&
    thumbTipToWrist > thumbIpToWrist * THUMB_OPEN_WRIST_DISTANCE_RATIO &&
    thumbTipToWrist > thumbMcpToWrist * THUMB_OPEN_MCP_DISTANCE_RATIO &&
    thumbTipToIndexMcp > palmWidth * THUMB_OPEN_INDEX_SEPARATION_RATIO &&
    thumbTipToPalmCenter > palmWidth * THUMB_OPEN_PALM_SEPARATION_RATIO &&
    thumbTipToPalmCenter > thumbMcpToPalmCenter;
  const isOpen =
    !thumbLooksFoldedForThree &&
    !thumbLooksFoldedInward &&
    (isStrictlyOpen ||
      openScore >= 0.52 ||
      (extendedLongFingerCount === 4 &&
        thumbTipToIndexMcp > palmWidth * THUMB_OPEN_FIVE_FINGER_INDEX_RATIO &&
        thumbTipToPalmCenter > palmWidth * THUMB_OPEN_FIVE_FINGER_PALM_RATIO &&
        thumbTipToWrist > thumbIpToWrist));
  const confidence =
    thumbLooksFoldedForThree || thumbLooksFoldedInward
      ? 0.9
      : clamp(Math.abs(openScore - 0.52) * 2.2, 0, 1);

  return {
    confidence,
    isOpen,
    openScore,
  };
};

const countFingers = (landmarks: NormalizedLandmark[]): number => {
  const longFingerCount = LONG_FINGER_JOINTS.reduce((total, finger) => {
    return total + (getLongFingerOpenAnalysis(landmarks, finger).isOpen ? 1 : 0);
  }, 0);
  let count = longFingerCount;

  if (getThumbOpenAnalysis(landmarks, longFingerCount).isOpen) {
    count += 1;
  }

  return count;
};

const countLongFingers = (landmarks: NormalizedLandmark[]): number => {
  return LONG_FINGER_JOINTS.reduce((total, finger) => {
    return total + (getLongFingerOpenAnalysis(landmarks, finger).isOpen ? 1 : 0);
  }, 0);
};

const getHandPoseConfidence = (
  landmarks: NormalizedLandmark[],
): number => {
  const longFingerAnalyses = LONG_FINGER_JOINTS.map((finger) =>
    getLongFingerOpenAnalysis(landmarks, finger),
  );
  const longFingerCount = longFingerAnalyses.reduce(
    (total, analysis) => total + (analysis.isOpen ? 1 : 0),
    0,
  );
  const thumbAnalysis = getThumbOpenAnalysis(landmarks, longFingerCount);
  const fingerConfidenceAverage =
    longFingerAnalyses.reduce(
      (total, analysis) => total + analysis.confidence,
      0,
    ) / longFingerAnalyses.length;
  const openScoreSpread =
    Math.max(...longFingerAnalyses.map((analysis) => analysis.openScore)) -
    Math.min(...longFingerAnalyses.map((analysis) => analysis.openScore));
  const stabilityScore = 1 - clamp(openScoreSpread * 0.55, 0, 0.35);

  return clamp(
    fingerConfidenceAverage * 0.56 +
    thumbAnalysis.confidence * 0.24 +
    stabilityScore * 0.2,
    0,
    1,
  );
};

const getHandInputConfidence = (landmarks: NormalizedLandmark[]): number => {
  const bounds = getLandmarkBounds(landmarks);
  const palmWidth = getDistance(landmarks[5], landmarks[17]);

  if (palmWidth <= 0 || bounds.height <= 0 || bounds.width <= 0) return 0;
  if (bounds.maxY > HAND_PRESENTATION_MAX_BOUND_Y) return 0;

  const palmCenter = getPalmCenter(landmarks);

  if (palmCenter.y > HAND_PRESENTATION_MAX_PALM_CENTER_Y) return 0;

  const area = bounds.width * bounds.height;
  const sizeScore = smoothStep(
    HAND_PRESENTATION_MIN_PALM_WIDTH,
    HAND_PRESENTATION_IDEAL_PALM_WIDTH,
    palmWidth,
  );
  const areaScore = smoothStep(
    HAND_PRESENTATION_MIN_AREA,
    HAND_PRESENTATION_IDEAL_AREA,
    area,
  );
  const verticalScore =
    palmCenter.y <= HAND_PRESENTATION_SAFE_PALM_CENTER_Y
      ? 1
      : 1 - smoothStep(
        HAND_PRESENTATION_SAFE_PALM_CENTER_Y,
        HAND_PRESENTATION_MAX_PALM_CENTER_Y,
        palmCenter.y,
      );
  const edgeScore =
    bounds.minX < 0.005 || bounds.maxX > 0.995 || bounds.minY < 0.005
      ? 0.88
      : 1;
  const isLowAndCollapsed =
    palmCenter.y > HAND_PRESENTATION_SAFE_PALM_CENTER_Y &&
    bounds.height < palmWidth * HAND_PRESENTATION_MIN_HEIGHT_RATIO;

  if (isLowAndCollapsed) return 0;

  return clamp(
    sizeScore * 0.28 +
    areaScore * 0.24 +
    verticalScore * 0.24 +
    edgeScore * 0.24,
    0,
    1,
  );
};

const isHandPresentedForInput = (landmarks: NormalizedLandmark[]): boolean => {
  return getHandInputConfidence(landmarks) >= INPUT_ACTIVE_CONFIDENCE_THRESHOLD;
};

const getMirroredCenterX = (landmarks: NormalizedLandmark[]): number => {
  return (
    landmarks.reduce((total, landmark) => total + landmark.x, 0) /
    landmarks.length
  );
};

const getHandSide = (landmarks: NormalizedLandmark[]): HandSide => {
  return getMirroredCenterX(landmarks) > 0.5 ? "left" : "right";
};

const getHandSideFromHandedness = (
  handedness?: Handedness,
): HandSide | null => {
  const label = handedness?.label;

  // MediaPipe handedness is calibrated for mirrored selfie input.
  // We send the raw camera frame and mirror only in CSS, so we invert it here.
  if (label === "Left") return "right";
  if (label === "Right") return "left";

  return null;
};

const getHandOrientationAnalysis = (
  landmarks: NormalizedLandmark[],
  side: HandSide,
  fingerCount: number,
  longFingerCount: number,
): HandOrientationAnalysis => {
  const wrist = landmarks[0];
  const indexMcp = landmarks[5];
  const pinkyMcp = landmarks[17];
  const palmWidthRaw = getDistance(indexMcp, pinkyMcp);
  const handLength = getDistance(wrist, landmarks[9]);
  const palmWidth = Math.max(palmWidthRaw, handLength * 0.6);
  const bounds = getLandmarkBounds(landmarks);
  const palmCenter = getPalmCenter(landmarks);
  const palmCross =
    (indexMcp.x - wrist.x) * (pinkyMcp.y - wrist.y) -
    (indexMcp.y - wrist.y) * (pinkyMcp.x - wrist.x);
  const normalizationBase =
    Math.max(palmWidth * Math.max(bounds.height, palmWidth), 0.0001);
  const orientedCross = side === "right" ? -palmCross : palmCross;
  const crossScore = clamp(orientedCross / normalizationBase, -1, 1);
  const palmDepth = getAverageLandmarkZ(landmarks, [0, 5, 9, 13, 17]);
  const fingerTipDepth = getAverageLandmarkZ(landmarks, [8, 12, 16, 20]);
  const tipDepthDelta = fingerTipDepth - palmDepth;
  const depthScore = clamp(
    -tipDepthDelta / HAND_COLOR_DEPTH_NORMALIZER,
    -1,
    1,
  );
  const thumbDepthDelta = (landmarks[4].z ?? palmDepth) - palmDepth;
  const thumbDepthScore = clamp(
    -thumbDepthDelta / HAND_COLOR_THUMB_DEPTH_NORMALIZER,
    -1,
    1,
  );
  let orientationScore =
    crossScore * HAND_COLOR_CROSS_WEIGHT +
    depthScore * HAND_COLOR_DEPTH_WEIGHT +
    thumbDepthScore * HAND_COLOR_THUMB_WEIGHT;
  let palmFacesCamera = orientationScore >= 0;

  if (!palmFacesCamera && fingerCount === 4 && longFingerCount === 4) {
    const thumbTipToPalmCenter = getDistance(landmarks[4], palmCenter);
    const thumbTipToNearestPalmEdge = Math.min(
      getDistance(landmarks[4], indexMcp),
      getDistance(landmarks[4], pinkyMcp),
    );
    const thumbLooksFoldedAcrossPalm =
      palmWidth > 0 &&
      thumbTipToPalmCenter < palmWidth * 0.92 &&
      thumbTipToNearestPalmEdge < palmWidth * 0.84;

    if (thumbLooksFoldedAcrossPalm) {
      orientationScore = Math.max(orientationScore, 0.38);
      palmFacesCamera = true;
    }
  }

  if (fingerCount === 4 && longFingerCount === 4) {
    const thumbTipToPalmCenter = getDistance(landmarks[4], palmCenter);
    const thumbTipToNearestPalmEdge = Math.min(
      getDistance(landmarks[4], indexMcp),
      getDistance(landmarks[4], pinkyMcp),
    );
    const thumbAcrossFront =
      thumbDepthDelta <= THUMB_FOUR_WHITE_FRONT_DEPTH &&
      thumbTipToNearestPalmEdge < palmWidth * THUMB_FOUR_WHITE_INDEX_RATIO &&
      thumbTipToPalmCenter < palmWidth * THUMB_FOUR_WHITE_PALM_RATIO;
    const thumbBehindPalm =
      thumbDepthDelta >= THUMB_FOUR_BLACK_BACK_DEPTH ||
      thumbTipToPalmCenter > palmWidth * THUMB_FOUR_BLACK_PALM_RATIO;

    if (thumbAcrossFront) {
      orientationScore = Math.max(orientationScore, 0.44);
      palmFacesCamera = true;
    } else if (thumbBehindPalm) {
      orientationScore = Math.min(orientationScore, -0.44);
      palmFacesCamera = false;
    }
  }

  if (fingerCount === 5 && longFingerCount === 4) {
    const thumbTipToPalmCenter = getDistance(landmarks[4], palmCenter);
    const blackFiveScore =
      crossScore * 0.52 - depthScore * 0.2 - thumbDepthScore * 0.28;

    if (
      blackFiveScore > 0.18 ||
      (thumbTipToPalmCenter > palmWidth * 0.78 && thumbDepthDelta > -0.015)
    ) {
      orientationScore = Math.min(orientationScore, -0.34);
      palmFacesCamera = false;
    }
  }

  if (longFingerCount === 1) {
    // Profile view for 1 finger (number 6) often yields a slightly positive orientation score.
    // Bias it towards black (punggung) if it's not strongly white.
    if (orientationScore < 0.25) {
      orientationScore = Math.min(orientationScore, -0.3);
      palmFacesCamera = false;
    }
  }

  return {
    confidence: clamp(Math.abs(orientationScore), 0, 1),
    palmFacesCamera,
  };
};

const getHandCommandConfidence = (
  landmarks: NormalizedLandmark[],
  inputConfidence: number,
  orientationConfidence: number,
  poseConfidence: number,
): number => {
  const palmCenter = getPalmCenter(landmarks);
  const horizontalScore =
    palmCenter.x >= COMMAND_CENTER_IDEAL_MIN_X &&
      palmCenter.x <= COMMAND_CENTER_IDEAL_MAX_X
      ? 1
      : 1 -
      Math.max(
        smoothStep(
          0,
          COMMAND_CENTER_IDEAL_MIN_X - COMMAND_CENTER_SAFE_MIN_X,
          COMMAND_CENTER_IDEAL_MIN_X - palmCenter.x,
        ),
        smoothStep(
          0,
          COMMAND_CENTER_SAFE_MAX_X - COMMAND_CENTER_IDEAL_MAX_X,
          palmCenter.x - COMMAND_CENTER_IDEAL_MAX_X,
        ),
      );
  const verticalScore =
    palmCenter.y >= COMMAND_CENTER_IDEAL_MIN_Y &&
      palmCenter.y <= COMMAND_CENTER_IDEAL_MAX_Y
      ? 1
      : 1 -
      Math.max(
        smoothStep(
          0,
          COMMAND_CENTER_IDEAL_MIN_Y - COMMAND_CENTER_SAFE_MIN_Y,
          COMMAND_CENTER_IDEAL_MIN_Y - palmCenter.y,
        ),
        smoothStep(
          0,
          COMMAND_CENTER_SAFE_MAX_Y - COMMAND_CENTER_IDEAL_MAX_Y,
          palmCenter.y - COMMAND_CENTER_IDEAL_MAX_Y,
        ),
      );
  const withinSafeZone =
    palmCenter.x >= COMMAND_CENTER_SAFE_MIN_X &&
    palmCenter.x <= COMMAND_CENTER_SAFE_MAX_X &&
    palmCenter.y >= COMMAND_CENTER_SAFE_MIN_Y &&
    palmCenter.y <= COMMAND_CENTER_SAFE_MAX_Y;

  if (!withinSafeZone) return 0;

  return clamp(
    inputConfidence * 0.42 +
    horizontalScore * 0.16 +
    verticalScore * 0.16 +
    orientationConfidence * 0.14 +
    poseConfidence * 0.12,
    0,
    1,
  );
};

const getHandColor = (
  landmarks: NormalizedLandmark[],
  side: HandSide,
  fingerCount: number,
  longFingerCount: number,
): HandColor => {
  return getHandOrientationAnalysis(
    landmarks,
    side,
    fingerCount,
    longFingerCount,
  ).palmFacesCamera
    ? "white"
    : "black";
};

const getHandNumberValue = (hand: HandSignal): number => {
  if (hand.color === "white") return hand.fingerCount;

  // Black/punggung:
  // If all 5 fingers are open, it's 10.
  if (hand.fingerCount >= 5 && hand.longFingerCount >= 4) {
    return 10;
  }

  // Otherwise, only count long fingers, thumb excluded per RULE.md
  // "ibu jari tidak dipakai untuk menaikkan nilai digit"
  return hand.longFingerCount + 5;
};

const getHandDigitValue = (hand: HandSignal): number | null => {
  const value = getHandNumberValue(hand);

  if (value > 9) return null;
  return value;
};

const isIndexOnlyGesture = (hand: HandSignal): boolean => {
  const [indexFinger, middleFinger, ringFinger, pinkyFinger] =
    LONG_FINGER_JOINTS;
  const indexOpen = isLongFingerOpen(hand.landmarks, indexFinger);
  const otherFingerOpen =
    isLongFingerOpen(hand.landmarks, middleFinger) ||
    isLongFingerOpen(hand.landmarks, ringFinger) ||
    isLongFingerOpen(hand.landmarks, pinkyFinger);

  return indexOpen && !otherFingerOpen;
};

const isClosedFist = (hand: HandSignal): boolean => {
  return hand.fingerCount === 0 && hand.longFingerCount === 0;
};

const hasInputConfidence = (
  hand: HandSignal,
  threshold: number,
): boolean => {
  // Use a combined score approach instead of strict AND gates
  // This prevents one slightly-low score from blocking an otherwise clear detection
  const combinedScore =
    hand.inputConfidence * 0.45 +
    hand.commandConfidence * 0.30 +
    hand.poseConfidence * 0.25;

  return (
    combinedScore >= threshold &&
    hand.inputConfidence >= threshold * 0.65 &&
    hand.isActive
  );
};

const isOrientationReliable = (hand: HandSignal): boolean => {
  return hand.orientationConfidence >= ORIENTATION_CONFIDENCE_THRESHOLD;
};

const buildHandSignals = (
  landmarksCollection: NormalizedLandmark[][],
  handednessCollection?: Handedness[],
): HandSignal[] => {
  const signals = landmarksCollection.map((landmarks, index) => {
    const side =
      getHandSideFromHandedness(handednessCollection?.[index]) ??
      getHandSide(landmarks);
    const inputConfidence = getHandInputConfidence(landmarks);
    const fingerCount = countFingers(landmarks);
    const longFingerCount = countLongFingers(landmarks);
    const orientationAnalysis = getHandOrientationAnalysis(
      landmarks,
      side,
      fingerCount,
      longFingerCount,
    );
    const color: HandColor = orientationAnalysis.palmFacesCamera
      ? "white"
      : "black";
    const poseConfidence = getHandPoseConfidence(landmarks);
    const commandConfidence = getHandCommandConfidence(
      landmarks,
      inputConfidence,
      orientationAnalysis.confidence,
      poseConfidence,
    );

    return {
      bounds: getLandmarkBounds(landmarks),
      commandConfidence,
      color,
      fingerCount,
      inputConfidence,
      isActive: inputConfidence >= INPUT_ACTIVE_CONFIDENCE_THRESHOLD,
      isCommandReady: commandConfidence >= COMMAND_READY_THRESHOLD,
      landmarks,
      longFingerCount,
      orientationConfidence: orientationAnalysis.confidence,
      palmWidth: getDistance(landmarks[5], landmarks[17]),
      poseConfidence,
      side,
    };
  });

  return signals.sort((firstSignal, secondSignal) => {
    if (firstSignal.side === secondSignal.side) {
      return (
        getMirroredCenterX(secondSignal.landmarks) -
        getMirroredCenterX(firstSignal.landmarks)
      );
    }

    return firstSignal.side === "left" ? -1 : 1;
  });
};

const detectNumber = (hands: HandSignal[]): NumberDetection | null => {
  if (hands.length === 0) return null;

  if (hands.length === 1) {
    const [hand] = hands;

    if (!hasInputConfidence(hand, INPUT_SINGLE_HAND_CONFIDENCE_THRESHOLD)) {
      return null;
    }

    if (!isOrientationReliable(hand)) {
      return null;
    }

    const value = getHandNumberValue(hand);

    return {
      detail: `Satu tangan: ${value}`,
      mode: "single-hand",
      value,
    };
  }

  if (hands.length !== 2) return null;

  const leftHand = hands.find((hand) => hand.side === "left");
  const rightHand = hands.find((hand) => hand.side === "right");

  if (!leftHand || !rightHand) return null;

  if (
    !hasInputConfidence(leftHand, INPUT_DOUBLE_HAND_CONFIDENCE_THRESHOLD) ||
    !hasInputConfidence(rightHand, INPUT_DOUBLE_HAND_CONFIDENCE_THRESHOLD)
  ) {
    return null;
  }

  if (!isOrientationReliable(leftHand) || !isOrientationReliable(rightHand)) {
    return null;
  }

  if (leftHand.side !== "left" || rightHand.side !== "right") return null;

  const leftNumberValue = getHandNumberValue(leftHand);
  const leftValue = leftNumberValue === 10 ? 10 : getHandDigitValue(leftHand);
  const rightValue = getHandDigitValue(rightHand);

  if (leftValue === null || rightValue === null) return null;

  const value = leftValue * 10 + rightValue;

  if (value > 100 || (leftValue === 10 && rightValue !== 0)) return null;

  return {
    detail: `Digit: ${leftValue}${rightValue}`,
    mode: "double-hand",
    value,
  };
};

const detectOperator = (
  hands: HandSignal[],
): Operator | null => {
  if (hands.length !== 2) return null;
  if (
    hands.some(
      (hand) => !hasInputConfidence(hand, INPUT_OPERATOR_CONFIDENCE_THRESHOLD),
    )
  ) {
    return null;
  }

  const [firstHand, secondHand] = hands;

  if (
    isClosedFist(firstHand) &&
    isClosedFist(secondHand) &&
    Math.abs(firstHand.landmarks[0].y - secondHand.landmarks[0].y) >
    Math.abs(firstHand.landmarks[0].x - secondHand.landmarks[0].x) * 1.35
  ) {
    return ":";
  }

  if (!isIndexOnlyGesture(firstHand) || !isIndexOnlyGesture(secondHand)) {
    return null;
  }

  const hand1 = firstHand.landmarks;
  const hand2 = secondHand.landmarks;
  const h1Tip = hand1[8];
  const h1Mcp = hand1[5];
  const h2Tip = hand2[8];
  const h2Mcp = hand2[5];

  const h1Center = {
    x: (h1Tip.x + h1Mcp.x) / 2,
    y: (h1Tip.y + h1Mcp.y) / 2,
    z: 0,
  };
  const h2Center = {
    x: (h2Tip.x + h2Mcp.x) / 2,
    y: (h2Tip.y + h2Mcp.y) / 2,
    z: 0,
  };

  const distance = getDistance(h1Center, h2Center);

  if (distance >= 0.18) return null;

  const h1Delta = {
    x: Math.abs(h1Tip.x - h1Mcp.x),
    y: Math.abs(h1Tip.y - h1Mcp.y),
  };
  const h2Delta = {
    x: Math.abs(h2Tip.x - h2Mcp.x),
    y: Math.abs(h2Tip.y - h2Mcp.y),
  };
  const h1IsVertical = h1Delta.y > h1Delta.x * 1.25;
  const h2IsVertical = h2Delta.y > h2Delta.x * 1.25;
  const h1IsHorizontal = h1Delta.x > h1Delta.y * 1.25;
  const h2IsHorizontal = h2Delta.x > h2Delta.y * 1.25;

  if (h1IsVertical !== h2IsVertical) return "+";
  if (h1IsHorizontal && h2IsHorizontal) return "-";

  return "x";
};

const getAutoLockSecondsLabel = (remainingMs: number): string => {
  const remainingSeconds = Math.max(0, Math.ceil(remainingMs / 100) / 10);

  return remainingSeconds.toFixed(1);
};

function App() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const historyListRef = useRef<HTMLDivElement | null>(null);
  const animationFrameRef = useRef<number | null>(null);
  const celebrationTimeoutRef = useRef<number | null>(null);
  const cameraStreamRef = useRef<MediaStream | null>(null);
  const currentStateRef = useRef<AppState>(STATES.WAIT_NUM1);
  const autoLockCountdownRef = useRef<string | null>(null);
  const currentDetectedValueRef = useRef<DetectionValue | null>(null);
  const currentDetectionRef = useRef<DetectionDisplayValue>("0");
  const isCameraStartedRef = useRef(false);
  const isProcessingFrameRef = useRef(false);
  const audioCacheRef = useRef(new Map<string, HTMLAudioElement>());
  const geminiAudioUrlCacheRef = useRef(new Map<string, string>());
  const activeVoiceAudioRef = useRef<HTMLAudioElement | null>(null);
  const voiceAbortControllerRef = useRef<AbortController | null>(null);
  const voicePlaybackSessionRef = useRef(0);
  const voiceQueueRef = useRef<Promise<void>>(Promise.resolve());
  const missingVoiceClipKeysRef = useRef(new Set<string>());
  const practiceQuestionRef = useRef<PracticeQuestion | null>(null);

  const availableCamerasRef = useRef<MediaDeviceInfo[]>([]);
  const activeCameraIdRef = useRef<string | null>(null);
  const [availableCameras, setAvailableCameras] = useState<MediaDeviceInfo[]>([]);
  const [activeCameraId, setActiveCameraId] = useState<string>("");
  const [isCameraDropdownOpen, setIsCameraDropdownOpen] = useState(false);

  useEffect(() => {
    const initCameras = async () => {
      try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const cameras = devices.filter((d) => d.kind === "videoinput");
        availableCamerasRef.current = cameras;
        setAvailableCameras(cameras);
      } catch (err) {
        console.error("Failed to enumerate devices", err);
      }
    };
    void initCameras();
  }, []);

  const handleSelectCamera = useCallback(async (deviceId: string) => {
    activeCameraIdRef.current = deviceId;
    setActiveCameraId(deviceId);

    try {
      if (cameraStreamRef.current) {
        cameraStreamRef.current.getTracks().forEach((t) => t.stop());
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          deviceId: { exact: deviceId },
          height: { ideal: 1080, min: 480 },
          width: { ideal: 1920, min: 640 },
        },
      });

      cameraStreamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
    } catch (err) {
      console.error("Failed to switch camera", err);
    }
  }, []);

  const speechVoiceRef = useRef<SpeechSynthesisVoice | null>(null);
  const speechTimeoutRef = useRef<number | null>(null);
  const persistentAudioContextRef = useRef<AudioContext | null>(null);
  const audioUnlockedRef = useRef(false);
  const lockButtonRef = useRef<LockButtonState>({
    disabled: true,
    label: "KUNCI",
  });
  const detectionSmoothingRef = useRef<DetectionSmoothingState>({
    candidate: null,
    candidateFrameCount: 0,
    stableValue: null,
    lastStableAt: 0,
  });
  const autoLockRef = useRef<AutoLockState>({
    lockedValue: null,
    startedAt: 0,
    value: null,
  });
  const commitDetectionValueRef = useRef<
    (detectedValue: DetectionValue) => void
  >(() => undefined);
  const runInputPipelineRef = useRef<
    (hands: HandSignal[], activeState: AppState) => void
  >(() => undefined);
  const updateSmoothedDetectionRef = useRef<
    (detectedNow: DetectionValue | null) => void
  >(() => undefined);

  const [currentState, setCurrentState] = useState<AppState>(STATES.WAIT_NUM1);
  const [autoLockCountdown, setAutoLockCountdown] = useState<string | null>(
    null,
  );
  const [currentDetectedValue, setCurrentDetectedValue] =
    useState<DetectionValue | null>(null);
  const [currentDetection, setCurrentDetection] =
    useState<DetectionDisplayValue>("0");
  const [equation, setEquation] = useState<EquationValues>(initialEquation);
  const [history, setHistory] = useState<CalculationHistoryItem[]>([]);
  const [practiceQuestion, setPracticeQuestion] = useState<PracticeQuestion | null>(
    null,
  );
  const [practiceStatus, setPracticeStatus] = useState<PracticeStatus | null>(null);
  const [lockButton, setLockButton] = useState<LockButtonState>({
    disabled: true,
    label: "KUNCI",
  });
  const [isResultCelebrating, setIsResultCelebrating] = useState(false);
  const [isInstructionsOpen, setIsInstructionsOpen] = useState(false);

  const instruction = useMemo(
    () => getInstruction(currentState, practiceQuestion, practiceStatus),
    [currentState, practiceQuestion, practiceStatus],
  );
  const isResetDisabled =
    currentState === STATES.WAIT_NUM1 &&
    equation.num1 === "?" &&
    equation.operator === "" &&
    equation.num2 === "" &&
    equation.result === "?" &&
    !isResultCelebrating;

  const applyDetectionState = useCallback(
    (
      detectedValue: DetectionValue | null,
      detectionDisplay: DetectionDisplayValue,
      nextLockButton: LockButtonState,
      nextAutoLockCountdown: string | null = null,
    ) => {
      if (currentDetectedValueRef.current !== detectedValue) {
        currentDetectedValueRef.current = detectedValue;
        setCurrentDetectedValue(detectedValue);
      }

      if (currentDetectionRef.current !== detectionDisplay) {
        currentDetectionRef.current = detectionDisplay;
        setCurrentDetection(detectionDisplay);
      }

      if (
        lockButtonRef.current.disabled !== nextLockButton.disabled ||
        lockButtonRef.current.label !== nextLockButton.label
      ) {
        lockButtonRef.current = nextLockButton;
        setLockButton(nextLockButton);
      }

      if (autoLockCountdownRef.current !== nextAutoLockCountdown) {
        autoLockCountdownRef.current = nextAutoLockCountdown;
        setAutoLockCountdown(nextAutoLockCountdown);
      }
    },
    [],
  );

  const stopCurrentVoicePlayback = useCallback(
    (options?: { clearQueue?: boolean }) => {
      if (options?.clearQueue) {
        voicePlaybackSessionRef.current += 1;
        voiceQueueRef.current = Promise.resolve();
      }

      if (voiceAbortControllerRef.current) {
        voiceAbortControllerRef.current.abort();
        voiceAbortControllerRef.current = null;
      }

      if (activeVoiceAudioRef.current) {
        activeVoiceAudioRef.current.pause();
        activeVoiceAudioRef.current.src = "";
        activeVoiceAudioRef.current = null;
      }

      if (speechTimeoutRef.current !== null) {
        window.clearTimeout(speechTimeoutRef.current);
        speechTimeoutRef.current = null;
      }

      if (typeof window !== "undefined" && "speechSynthesis" in window) {
        window.speechSynthesis.cancel();
      }
    },
    [],
  );

  const speakText = useCallback(
    (text: string): Promise<boolean> => {
      if (typeof window === "undefined" || !("speechSynthesis" in window)) {
        return Promise.resolve(false);
      }

      stopCurrentVoicePlayback();

      const availableVoices = window.speechSynthesis.getVoices();

      if (!speechVoiceRef.current && availableVoices.length > 0) {
        speechVoiceRef.current =
          availableVoices.find((voice) => voice.lang.toLowerCase().startsWith("id")) ??
          availableVoices.find((voice) =>
            /indonesia|female|zira|aria|katja/i.test(voice.name),
          ) ??
          availableVoices[0] ??
          null;
      }

      const utterance = new SpeechSynthesisUtterance(text);
      utterance.lang = "id-ID";
      utterance.rate = 0.9;
      utterance.pitch = 1.02;
      utterance.volume = 1;

      if (speechVoiceRef.current) {
        utterance.voice = speechVoiceRef.current;
        utterance.lang = speechVoiceRef.current.lang;
      }

      return new Promise((resolve) => {
        let isSettled = false;
        let safetyTimeout: number | null = null;

        const settle = (played: boolean) => {
          if (isSettled) return;
          isSettled = true;
          if (safetyTimeout !== null) {
            window.clearTimeout(safetyTimeout);
            safetyTimeout = null;
          }
          resolve(played);
        };

        utterance.onend = () => settle(true);
        utterance.onerror = () => settle(false);

        // Safety timeout: if speech doesn't finish within 15s, resolve
        safetyTimeout = window.setTimeout(() => {
          safetyTimeout = null;
          try { window.speechSynthesis.cancel(); } catch { /* ignore */ }
          settle(false);
        }, 15000);

        speechTimeoutRef.current = window.setTimeout(() => {
          try {
            // Cancel any stale queue to prevent Chrome silently failing
            window.speechSynthesis.cancel();
            window.speechSynthesis.speak(utterance);
          } catch {
            settle(false);
          } finally {
            speechTimeoutRef.current = null;
          }
        }, 80);
      });
    },
    [stopCurrentVoicePlayback],
  );

  const playVoiceClip = useCallback((key: string): Promise<boolean> => {
    if (typeof window === "undefined") return Promise.resolve(false);
    if (missingVoiceClipKeysRef.current.has(key)) return Promise.resolve(false);

    let audioElement = audioCacheRef.current.get(key);

    if (!audioElement) {
      audioElement = new Audio(`${VOICE_ASSET_BASE_PATH}/${key}.mp3`);
      audioElement.preload = "auto";
      audioElement.addEventListener("error", () => {
        missingVoiceClipKeysRef.current.add(key);
        audioCacheRef.current.delete(key);
      });
      audioCacheRef.current.set(key, audioElement);
    }

    const clonedAudio = audioElement.cloneNode(true);

    if (!(clonedAudio instanceof HTMLAudioElement)) {
      return Promise.resolve(false);
    }

    stopCurrentVoicePlayback();
    activeVoiceAudioRef.current = clonedAudio;

    return new Promise((resolve) => {
      let isSettled = false;

      const settle = (played: boolean) => {
        if (isSettled) return;
        isSettled = true;
        if (activeVoiceAudioRef.current === clonedAudio) {
          activeVoiceAudioRef.current = null;
        }
        resolve(played);
      };

      clonedAudio.addEventListener(
        "ended",
        () => settle(true),
        { once: true },
      );
      clonedAudio.addEventListener(
        "error",
        (event) => {
          const mediaError = (event.target as HTMLAudioElement)?.error;
          // Only blacklist on actual network/decode errors (missing file), not playback policy
          if (mediaError && mediaError.code === MediaError.MEDIA_ERR_SRC_NOT_SUPPORTED) {
            missingVoiceClipKeysRef.current.add(key);
            audioCacheRef.current.delete(key);
          }
          settle(false);
        },
        { once: true },
      );

      void clonedAudio.play().catch(() => {
        // play() can fail due to autoplay policy, don't blacklist the key
        settle(false);
      });
    });
  }, [stopCurrentVoicePlayback]);

  const playGeminiAudio = useCallback(
    async (sessionId: number, audioUrl: string): Promise<boolean> => {
      if (typeof window === "undefined") return false;
      if (sessionId !== voicePlaybackSessionRef.current) return false;

      stopCurrentVoicePlayback();

      return new Promise((resolve) => {
        const audioElement = new Audio(audioUrl);
        activeVoiceAudioRef.current = audioElement;

        audioElement.addEventListener(
          "ended",
          () => {
            if (activeVoiceAudioRef.current === audioElement) {
              activeVoiceAudioRef.current = null;
            }
            resolve(true);
          },
          { once: true },
        );

        audioElement.addEventListener(
          "error",
          () => {
            if (activeVoiceAudioRef.current === audioElement) {
              activeVoiceAudioRef.current = null;
            }
            resolve(false);
          },
          { once: true },
        );

        void audioElement.play().catch(() => {
          if (activeVoiceAudioRef.current === audioElement) {
            activeVoiceAudioRef.current = null;
          }
          resolve(false);
        });
      });
    },
    [stopCurrentVoicePlayback],
  );

  const speakWithGemini = useCallback(
    async ({
      key,
      sessionId,
      text,
    }: GeminiTtsRequest): Promise<boolean> => {
      if (typeof window === "undefined") return false;
      if (sessionId !== voicePlaybackSessionRef.current) return false;

      const apiKey = import.meta.env.VITE_GEMINI_API_KEY?.trim();

      if (!apiKey) return false;

      const cachedAudioUrl = geminiAudioUrlCacheRef.current.get(key);

      if (cachedAudioUrl) {
        return playGeminiAudio(sessionId, cachedAudioUrl);
      }

      const model =
        import.meta.env.VITE_GEMINI_TTS_MODEL?.trim() ||
        DEFAULT_GEMINI_TTS_MODEL;
      const voiceName =
        import.meta.env.VITE_GEMINI_TTS_VOICE?.trim() ||
        DEFAULT_GEMINI_TTS_VOICE;
      const controller = new AbortController();

      voiceAbortControllerRef.current = controller;

      try {
        const response = await fetch(
          `${GEMINI_TTS_ENDPOINT_BASE}/${model}:generateContent?key=${apiKey}`,
          {
            body: JSON.stringify({
              contents: [
                {
                  parts: [{ text: buildGeminiSpeechPrompt(text) }],
                },
              ],
              generationConfig: {
                responseModalities: ["AUDIO"],
                speechConfig: {
                  voiceConfig: {
                    prebuiltVoiceConfig: {
                      voiceName,
                    },
                  },
                },
              },
            }),
            headers: {
              "Content-Type": "application/json",
            },
            method: "POST",
            signal: controller.signal,
          },
        );

        if (!response.ok) {
          return false;
        }

        const payload = (await response.json()) as {
          candidates?: Array<{
            content?: {
              parts?: Array<{
                inlineData?: {
                  data?: string;
                };
              }>;
            };
          }>;
        };
        const inlineAudio =
          payload.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;

        if (!inlineAudio || sessionId !== voicePlaybackSessionRef.current) {
          return false;
        }

        const pcmBytes = decodeBase64ToBytes(inlineAudio);
        const audioBlob = createWaveBlobFromPcm(
          pcmBytes,
          GEMINI_TTS_SAMPLE_RATE,
        );
        const audioUrl = URL.createObjectURL(audioBlob);

        geminiAudioUrlCacheRef.current.set(key, audioUrl);

        return playGeminiAudio(sessionId, audioUrl);
      } catch (error) {
        if (
          error instanceof DOMException &&
          error.name === "AbortError"
        ) {
          return false;
        }

        return false;
      } finally {
        if (voiceAbortControllerRef.current === controller) {
          voiceAbortControllerRef.current = null;
        }
      }
    },
    [playGeminiAudio],
  );

  const announceVoice = useCallback(
    ({ allowFallback = true, fallbackText, key }: VoiceRequest) => {
      const sessionId = voicePlaybackSessionRef.current;
      const useGeminiOnly = hasGeminiTtsConfigured();

      voiceQueueRef.current = voiceQueueRef.current
        .catch(() => undefined)
        .then(async () => {
          if (sessionId !== voicePlaybackSessionRef.current) return;

          const geminiCacheKey = fallbackText ? `${key}:${fallbackText}` : key;

          if (fallbackText) {
            const geminiPlayed = await speakWithGemini({
              key: geminiCacheKey,
              sessionId,
              text: fallbackText,
            });

            if (
              sessionId !== voicePlaybackSessionRef.current ||
              geminiPlayed
            ) {
              return;
            }

            if (useGeminiOnly) {
              return;
            }

            const clipPlayed = await playVoiceClip(key);

            if (
              sessionId !== voicePlaybackSessionRef.current ||
              clipPlayed ||
              !allowFallback
            ) {
              return;
            }

            await speakText(fallbackText);
            return;
          }

          await playVoiceClip(key);
        });
    },
    [playVoiceClip, speakText, speakWithGemini],
  );

  const getOrCreateAudioContext = useCallback((): AudioContext | null => {
    if (typeof window === "undefined") return null;

    const AudioContextClass =
      window.AudioContext ||
      (window as typeof window & {
        webkitAudioContext?: typeof AudioContext;
      }).webkitAudioContext;

    if (!AudioContextClass) return null;

    if (
      !persistentAudioContextRef.current ||
      persistentAudioContextRef.current.state === "closed"
    ) {
      try {
        persistentAudioContextRef.current = new AudioContextClass();
      } catch {
        return null;
      }
    }

    const ctx = persistentAudioContextRef.current;

    if (ctx.state === "suspended") {
      void ctx.resume().catch(() => undefined);
    }

    return ctx;
  }, []);

  const unlockAudio = useCallback(() => {
    if (audioUnlockedRef.current) return;
    audioUnlockedRef.current = true;

    const ctx = getOrCreateAudioContext();
    if (!ctx) return;

    // Play a silent buffer to unlock audio on iOS/Safari
    try {
      const buffer = ctx.createBuffer(1, 1, 22050);
      const source = ctx.createBufferSource();
      source.buffer = buffer;
      source.connect(ctx.destination);
      source.start(0);
    } catch {
      // Ignore errors during unlock
    }
  }, [getOrCreateAudioContext]);

  const playTone = useCallback((frequencies: number[], durationMs: number) => {
    const audioContext = getOrCreateAudioContext();
    if (!audioContext) return;

    const now = audioContext.currentTime;

    frequencies.forEach((frequency, index) => {
      const oscillator = audioContext.createOscillator();
      const gainNode = audioContext.createGain();
      const startAt = now + index * 0.08;
      const endAt = startAt + durationMs / 1000;

      oscillator.type = "triangle";
      oscillator.frequency.setValueAtTime(frequency, startAt);

      gainNode.gain.setValueAtTime(0.0001, startAt);
      gainNode.gain.exponentialRampToValueAtTime(0.08, startAt + 0.02);
      gainNode.gain.exponentialRampToValueAtTime(0.0001, endAt);

      oscillator.connect(gainNode);
      gainNode.connect(audioContext.destination);
      oscillator.start(startAt);
      oscillator.stop(endAt);
    });
  }, [getOrCreateAudioContext]);

  const triggerConfetti = useCallback(() => {
    var duration = 15 * 1000;
    var animationEnd = Date.now() + duration;
    var defaults = { startVelocity: 30, spread: 360, ticks: 60, zIndex: 999 };

    function randomInRange(min: number, max: number) {
      return Math.random() * (max - min) + min;
    }

    var interval = setInterval(function () {
      var timeLeft = animationEnd - Date.now();

      if (timeLeft <= 0) {
        return clearInterval(interval);
      }

      var particleCount = 50 * (timeLeft / duration);
      // since particles fall down, start a bit higher than random
      confetti({ ...defaults, particleCount, origin: { x: randomInRange(0.1, 0.3), y: Math.random() - 0.2 } });
      confetti({ ...defaults, particleCount, origin: { x: randomInRange(0.7, 0.9), y: Math.random() - 0.2 } });
    }, 250);

    // Stop after duration
    if (celebrationTimeoutRef.current !== null) {
      window.clearTimeout(celebrationTimeoutRef.current);
    }
    celebrationTimeoutRef.current = window.setTimeout(() => {
      clearInterval(interval);
      celebrationTimeoutRef.current = null;
    }, duration);
  }, []);

  const resetDetectionSmoothing = useCallback(
    (detectionDisplay: DetectionDisplayValue = "?") => {
      detectionSmoothingRef.current = {
        candidate: null,
        candidateFrameCount: 0,
        stableValue: null,
        lastStableAt: 0,
      };
      autoLockRef.current = {
        lockedValue: null,
        startedAt: 0,
        value: null,
      };

      applyDetectionState(null, detectionDisplay, {
        disabled: true,
        label: "KUNCI",
      });
    },
    [applyDetectionState],
  );

  const processAutoLock = useCallback(
    (
      stableValue: DetectionValue,
      now: number,
    ): { didCommit: boolean; remainingMs: number } => {
      const autoLockState = autoLockRef.current;

      if (currentStateRef.current === STATES.SHOW_RESULT) {
        return {
          didCommit: false,
          remainingMs: AUTO_LOCK_DELAY_MS,
        };
      }

      if (autoLockState.value !== stableValue) {
        autoLockRef.current = {
          lockedValue: null,
          startedAt: now,
          value: stableValue,
        };

        return {
          didCommit: false,
          remainingMs: AUTO_LOCK_DELAY_MS,
        };
      }

      const elapsedMs = now - autoLockState.startedAt;
      const remainingMs = Math.max(0, AUTO_LOCK_DELAY_MS - elapsedMs);

      if (
        remainingMs === 0 &&
        autoLockState.lockedValue !== stableValue
      ) {
        autoLockRef.current = {
          ...autoLockState,
          lockedValue: stableValue,
        };
        commitDetectionValueRef.current(stableValue);

        return {
          didCommit: true,
          remainingMs: 0,
        };
      }

      return {
        didCommit: false,
        remainingMs,
      };
    },
    [],
  );

  const updateSmoothedDetection = useCallback(
    (detectedNow: DetectionValue | null) => {
      const now = Date.now();
      const smoothingState = detectionSmoothingRef.current;

      if (detectedNow !== null) {
        if (smoothingState.candidate === detectedNow) {
          smoothingState.candidateFrameCount += 1;
        } else {
          smoothingState.candidate = detectedNow;
          smoothingState.candidateFrameCount = 1;
        }

        if (
          smoothingState.candidateFrameCount >= DETECTION_STABLE_FRAME_COUNT
        ) {
          smoothingState.stableValue = detectedNow;
          smoothingState.lastStableAt = now;
          const autoLockResult = processAutoLock(detectedNow, now);

          if (autoLockResult.didCommit) return;

          const autoLockSecondsLabel = getAutoLockSecondsLabel(
            autoLockResult.remainingMs,
          );

          applyDetectionState(
            detectedNow,
            detectedNow,
            {
              disabled: false,
              label: "KUNCI",
            },
            autoLockSecondsLabel,
          );
          return;
        }
      } else {
        smoothingState.candidate = null;
        smoothingState.candidateFrameCount = 0;
      }

      if (
        smoothingState.stableValue !== null &&
        now - smoothingState.lastStableAt <= DETECTION_LOST_GRACE_MS
      ) {
        const autoLockState = autoLockRef.current;
        const remainingMs =
          autoLockState.value === smoothingState.stableValue
            ? Math.max(
              1,
              AUTO_LOCK_DELAY_MS - (now - autoLockState.startedAt),
            )
            : AUTO_LOCK_DELAY_MS;

        applyDetectionState(
          smoothingState.stableValue,
          smoothingState.stableValue,
          {
            disabled: false,
            label: "KUNCI",
          },
          getAutoLockSecondsLabel(remainingMs),
        );
        return;
      }

      smoothingState.stableValue = null;
      autoLockRef.current = {
        lockedValue: null,
        startedAt: 0,
        value: null,
      };
      applyDetectionState(null, "?", {
        disabled: true,
        label: "KUNCI",
      });
    },
    [applyDetectionState, processAutoLock],
  );

  useEffect(() => {
    updateSmoothedDetectionRef.current = updateSmoothedDetection;
  }, [updateSmoothedDetection]);

  const updateCurrentState = useCallback(
    (nextState: AppState) => {
      currentStateRef.current = nextState;
      setCurrentState(nextState);
      autoLockRef.current = {
        lockedValue: null,
        startedAt: 0,
        value: null,
      };

      if (nextState !== STATES.SHOW_RESULT) {
        resetDetectionSmoothing();
      }
    },
    [resetDetectionSmoothing],
  );

  const finishSolvedEquation = useCallback(
    (
      num1: number,
      operator: Operator,
      num2: number,
      result: string,
      options?: {
        practiceMessage?: string;
        practiceSpeech?: string;
        successTone?: number[];
        triggerCelebrate?: boolean;
      },
    ) => {
      setEquation({
        num1: String(num1),
        operator,
        num2: String(num2),
        result,
      });
      setIsResultCelebrating(options?.triggerCelebrate ?? true);

      if (practiceQuestionRef.current && options?.practiceMessage) {
        setPracticeStatus({
          isCorrect: options.triggerCelebrate ?? false,
          message: options.practiceMessage,
        });

        if (options.practiceSpeech) {
          announceVoice({
            fallbackText: options.practiceSpeech,
            key: options.triggerCelebrate ? "practice-correct" : "practice-wrong",
          });
        }

        if (options.triggerCelebrate) {
          triggerConfetti();
        }

        playTone(options.successTone ?? [587, 784, 988], 190);
      } else {
        triggerConfetti();
        announceVoice({
          fallbackText: `${getEquationAnnouncement(
            num1,
            operator,
            num2,
            result,
          )}`,
          key: `result-finished-${num1}-${operator}-${num2}-${result}`,
        });
        playTone([587, 784, 988], 180);
      }

      updateCurrentState(STATES.SHOW_RESULT);
      const nextLockButton = {
        disabled: true,
        label: "SELESAI",
      };
      lockButtonRef.current = nextLockButton;
      setLockButton(nextLockButton);
      setHistory((previousHistory: CalculationHistoryItem[]) => [
        ...previousHistory,
        {
          num1,
          operator,
          num2,
          result,
        },
      ]);
    },
    [announceVoice, playTone, triggerConfetti, updateCurrentState],
  );

  const evaluatePracticeAnswer = useCallback(
    (detectedValue: DetectionValue) => {
      const activeQuestion = practiceQuestionRef.current;

      if (!activeQuestion) return false;

      const isOperatorQuestion = activeQuestion.missingField === "operator";

      if (isOperatorQuestion && typeof detectedValue === "number") {
        setPracticeStatus({
          isCorrect: false,
          message: "Soal ini sedang meminta operator, bukan angka.",
        });
        announceVoice({
          fallbackText: "Soal ini minta operator.",
          key: "practice-need-operator",
        });
        playTone([294, 262], 140);
        return true;
      }

      if (!isOperatorQuestion && typeof detectedValue !== "number") {
        setPracticeStatus({
          isCorrect: false,
          message: "Soal ini sedang meminta angka, bukan operator.",
        });
        announceVoice({
          fallbackText: "Soal ini minta angka.",
          key: "practice-need-number",
        });
        playTone([294, 262], 140);
        return true;
      }

      const isCorrect = detectedValue === activeQuestion.answer;
      const result = getCalculatedResult(
        activeQuestion.num1,
        activeQuestion.operator,
        activeQuestion.num2,
      );
      const solvedPrompt = `${activeQuestion.num1} ${activeQuestion.operator} ${activeQuestion.num2} = ${result}`;

      const resolvedNum1 = activeQuestion.missingField === "num1" ? Number(detectedValue) : activeQuestion.num1 as number;
      const resolvedOperator = activeQuestion.missingField === "operator" ? detectedValue as Operator : activeQuestion.operator as Operator;
      const resolvedNum2 = activeQuestion.missingField === "num2" ? Number(detectedValue) : activeQuestion.num2 as number;
      const fullEquationSpeech = `${getNumberAnnouncement(resolvedNum1)} ${getOperatorAnnouncement(resolvedOperator)} ${getNumberAnnouncement(resolvedNum2)} sama dengan ${getNumberAnnouncement(Number(result))}`;

      finishSolvedEquation(
        activeQuestion.num1,
        activeQuestion.operator,
        activeQuestion.num2,
        result,
        {
          practiceMessage: isCorrect
            ? `Benar! ${solvedPrompt}`
            : `Belum tepat. Jawaban yang benar adalah ${activeQuestion.missingField === "operator"
              ? activeQuestion.operator
              : activeQuestion.answer
            }`,
          practiceSpeech: isCorrect
            ? `Ya, benar. ${fullEquationSpeech}.`
            : `Belum tepat. Jawaban yang benar adalah ${activeQuestion.answerLabel}.`,
          successTone: isCorrect ? [659, 784, 988] : [330, 262],
          triggerCelebrate: isCorrect,
        },
      );

      return true;
    },
    [announceVoice, finishSolvedEquation, playTone],
  );

  const calculateResult = useCallback(
    (num1: number, operator: Operator, num2: number) => {
      const result = getCalculatedResult(num1, operator, num2);

      finishSolvedEquation(num1, operator, num2, result);
    },
    [finishSolvedEquation],
  );

  const commitDetectionValue = useCallback(
    (detectedValue: DetectionValue) => {
      const activeState = currentStateRef.current;
      const shouldAnnounceDetectionValue = false;

      if (shouldAnnounceDetectionValue) {
        announceVoice({
          fallbackText: getDetectionAnnouncement(detectedValue),
          key: getVoiceKeyForValue(detectedValue),
        });
      }
      playTone([523], 120);

      if (practiceQuestionRef.current && activeState !== STATES.SHOW_RESULT) {
        evaluatePracticeAnswer(detectedValue);
        return;
      }

      if (
        activeState === STATES.WAIT_NUM1 &&
        typeof detectedValue === "number"
      ) {
        setEquation((previousEquation: EquationValues) => ({
          ...previousEquation,
          num1: String(detectedValue),
        }));
        updateCurrentState(STATES.WAIT_OP);
        return;
      }

      if (
        activeState === STATES.WAIT_OP &&
        (detectedValue === "+" ||
          detectedValue === "-" ||
          detectedValue === "x" ||
          detectedValue === ":")
      ) {
        setEquation((previousEquation: EquationValues) => ({
          ...previousEquation,
          operator: detectedValue,
        }));
        updateCurrentState(STATES.WAIT_NUM2);
        return;
      }

      if (
        activeState === STATES.WAIT_NUM2 &&
        typeof detectedValue === "number"
      ) {
        const firstNumber = Number(equation.num1);
        const currentOperator = equation.operator as Operator;
        const secondNumber = detectedValue;

        setEquation((previousEquation: EquationValues) => ({
          ...previousEquation,
          num2: String(secondNumber),
        }));
        calculateResult(firstNumber, currentOperator, secondNumber);
      }
    },
    [
      announceVoice,
      calculateResult,
      equation.num1,
      equation.operator,
      evaluatePracticeAnswer,
      playTone,
      updateCurrentState,
    ],
  );

  useEffect(() => {
    commitDetectionValueRef.current = commitDetectionValue;
  }, [commitDetectionValue]);

  const handleLock = useCallback(() => {
    unlockAudio();
    if (currentDetectedValue === null) return;

    commitDetectionValue(currentDetectedValue);
  }, [commitDetectionValue, currentDetectedValue, unlockAudio]);

  const handleStartPractice = useCallback(() => {
    unlockAudio();
    stopCurrentVoicePlayback({ clearQueue: true });

    const nextQuestion = createPracticeQuestion();
    const nextState =
      nextQuestion.missingField === "operator"
        ? STATES.WAIT_OP
        : nextQuestion.missingField === "num1"
          ? STATES.WAIT_NUM1
          : STATES.WAIT_NUM2;

    practiceQuestionRef.current = nextQuestion;
    setPracticeQuestion(nextQuestion);
    setPracticeStatus(null);
    updateCurrentState(nextState);
    autoLockRef.current = {
      lockedValue: null,
      startedAt: 0,
      value: null,
    };
    setEquation(getPracticeEquationValues(nextQuestion));
    setIsResultCelebrating(false);
    announceVoice({
      fallbackText: `Soal baru. ${getPracticePromptAnnouncement(nextQuestion)}`,
      key: "practice-new-question",
    });
  }, [announceVoice, stopCurrentVoicePlayback, unlockAudio, updateCurrentState]);

  const handleNextPractice = useCallback(() => {
    handleStartPractice();
  }, [handleStartPractice]);

  const handleReset = useCallback(() => {
    unlockAudio();
    stopCurrentVoicePlayback({ clearQueue: true });

    updateCurrentState(STATES.WAIT_NUM1);
    autoLockRef.current = {
      lockedValue: null,
      startedAt: 0,
      value: null,
    };
    setEquation(initialEquation);
    setIsResultCelebrating(false);
    practiceQuestionRef.current = null;
    setPracticeQuestion(null);
    setPracticeStatus(null);
  }, [stopCurrentVoicePlayback, unlockAudio, updateCurrentState]);

  const runInputPipeline = useCallback(
    (hands: HandSignal[], activeState: AppState) => {
      let detectedNow: DetectionValue | null = null;

      if (hands.length > 0) {
        if (
          activeState === STATES.WAIT_NUM1 ||
          activeState === STATES.WAIT_NUM2
        ) {
          const numberDetection = detectNumber(hands);

          if (numberDetection) {
            detectedNow = numberDetection.value;
          }
        } else if (activeState === STATES.WAIT_OP) {
          detectedNow = detectOperator(hands);
        }
      }

      if (activeState !== STATES.SHOW_RESULT) {
        updateSmoothedDetectionRef.current(detectedNow);
      }
    },
    [],
  );

  useEffect(() => {
    runInputPipelineRef.current = runInputPipeline;
  }, [runInputPipeline]);

  useEffect(() => {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) {
      return;
    }

    const loadPreferredVoice = () => {
      const availableVoices = window.speechSynthesis.getVoices();

      if (availableVoices.length === 0) return;

      speechVoiceRef.current =
        availableVoices.find((voice) => voice.lang.toLowerCase().startsWith("id")) ??
        availableVoices.find((voice) =>
          /indonesia|female|zira|aria|katja/i.test(voice.name),
        ) ??
        availableVoices[0] ??
        null;
    };

    loadPreferredVoice();
    window.speechSynthesis.onvoiceschanged = loadPreferredVoice;

    return () => {
      window.speechSynthesis.onvoiceschanged = null;
    };
  }, []);

  useEffect(() => {
    const handleFirstInteraction = () => {
      unlockAudio();
    };

    window.addEventListener("click", handleFirstInteraction, { once: true });
    window.addEventListener("touchstart", handleFirstInteraction, { once: true });
    window.addEventListener("keydown", handleFirstInteraction, { once: true });

    return () => {
      window.removeEventListener("click", handleFirstInteraction);
      window.removeEventListener("touchstart", handleFirstInteraction);
      window.removeEventListener("keydown", handleFirstInteraction);
    };
  }, [unlockAudio]);

  useEffect(() => {
    return () => {
      if (celebrationTimeoutRef.current !== null) {
        window.clearTimeout(celebrationTimeoutRef.current);
      }

      stopCurrentVoicePlayback({ clearQueue: true });
      geminiAudioUrlCacheRef.current.forEach((audioUrl: string) => {
        URL.revokeObjectURL(audioUrl);
      });
      geminiAudioUrlCacheRef.current.clear();

      if (persistentAudioContextRef.current && persistentAudioContextRef.current.state !== "closed") {
        void persistentAudioContextRef.current.close().catch(() => undefined);
        persistentAudioContextRef.current = null;
      }
    };
  }, [stopCurrentVoicePlayback]);

  useEffect(() => {
    historyListRef.current?.scrollTo({
      top: 0,
    });
  }, [history]);

  useEffect(() => {
    const videoElement = videoRef.current;
    const canvasElement = canvasRef.current;
    const canvasContext = canvasElement?.getContext("2d");

    if (
      !videoElement ||
      !canvasElement ||
      !canvasContext ||
      isCameraStartedRef.current
    ) {
      return;
    }

    let isMounted = true;
    isCameraStartedRef.current = true;

    const hands = createHands();
    const handsReady = hands.initialize?.() ?? Promise.resolve();

    hands.onResults((results) => {
      canvasContext.save();
      canvasContext.clearRect(0, 0, canvasElement.width, canvasElement.height);

      const landmarksCollection = results.multiHandLandmarks ?? [];
      const handednessCollection = results.multiHandedness ?? [];
      const activeState = currentStateRef.current;
      const handSignals = buildHandSignals(
        landmarksCollection,
        handednessCollection,
      );
      const activeHandSignals = handSignals.filter((hand) => hand.isActive);

      if (handSignals.length > 0) {
        handSignals.forEach((handSignal) => {
          if (!handSignal.isActive) return;

          drawConnectors(canvasContext, handSignal.landmarks, HAND_CONNECTIONS, {
            color: "#00FF00",
            lineWidth: 5,
          });
          drawLandmarks(canvasContext, handSignal.landmarks, {
            color: "#FF0000",
            lineWidth: 2,
          });
        });
      }

      runInputPipelineRef.current(activeHandSignals, activeState);

      canvasContext.restore();
    });

    const processVideoFrame = async () => {
      if (!isMounted) return;

      if (
        videoElement.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA &&
        videoElement.videoWidth > 0 &&
        videoElement.videoHeight > 0 &&
        !isProcessingFrameRef.current
      ) {
        isProcessingFrameRef.current = true;

        try {
          if (canvasElement.width !== videoElement.videoWidth) {
            canvasElement.width = videoElement.videoWidth;
          }

          if (canvasElement.height !== videoElement.videoHeight) {
            canvasElement.height = videoElement.videoHeight;
          }

          await hands.send({ image: videoElement });
        } catch {
          updateSmoothedDetectionRef.current(null);
        } finally {
          isProcessingFrameRef.current = false;
        }
      }

      animationFrameRef.current = window.requestAnimationFrame(
        processVideoFrame,
      );
    };

    const startCamera = async () => {
      try {
        const [stream] = await Promise.all([
          navigator.mediaDevices.getUserMedia({
            audio: false,
            video: activeCameraIdRef.current ? {
              deviceId: { exact: activeCameraIdRef.current },
              height: { ideal: 1080, min: 480 },
              width: { ideal: 1920, min: 640 },
            } : {
              facingMode: "user",
              height: { ideal: 1080, min: 480 },
              width: { ideal: 1920, min: 640 },
            },
          }),
          handsReady,
        ]);

        if (!isMounted) {
          stream.getTracks().forEach((track: MediaStreamTrack) => track.stop());
          return;
        }

        if (stream.getVideoTracks().length > 0) {
          const track = stream.getVideoTracks()[0];
          const settings = track.getSettings();
          if (settings.deviceId) {
            activeCameraIdRef.current = settings.deviceId;
            setActiveCameraId(settings.deviceId);
          }
        }

        cameraStreamRef.current = stream;
        videoElement.srcObject = stream;
        await videoElement.play();

        await processVideoFrame();
      } catch {
        isCameraStartedRef.current = false;
        updateSmoothedDetectionRef.current(null);
      }
    };

    void startCamera();

    return () => {
      isMounted = false;
      isCameraStartedRef.current = false;

      if (animationFrameRef.current !== null) {
        window.cancelAnimationFrame(animationFrameRef.current);
        animationFrameRef.current = null;
      }

      cameraStreamRef.current?.getTracks().forEach((track: MediaStreamTrack) => track.stop());
      cameraStreamRef.current = null;
      videoElement.srcObject = null;
      hands.close?.();
    };
  }, []);

  return (
    <div className="mx-auto flex w-[1560px] shrink-0 items-center justify-center gap-[20px]">
      <div className="flex w-[420px] shrink-0 items-stretch justify-end">
        <div className="flex h-[700px] w-full flex-col gap-5 rounded-[30px] border-[6px] border-primary bg-card-white p-[28px] practice-panel">
          <div className="flex flex-col items-center gap-2 text-center">
            <div className="flex w-full items-center justify-between gap-2">
              <div className="whitespace-nowrap rounded-full border-[3px] border-primary bg-[#e8fbff] px-4 py-1 text-[0.9rem] font-extrabold uppercase tracking-normal text-primary practice-badge">Mode Latihan</div>
              <div className="whitespace-nowrap rounded-full border-[3px] border-success bg-[#ecfff8] px-4 py-1 text-[0.9rem] font-extrabold text-success practice-chip">Auto Lock 3.5 dtk</div>
            </div>
            <h2 className="text-[2rem] font-extrabold text-primary max-sm:text-[1.6rem]">Latihan Soal</h2>
            <p className="max-w-[360px] text-[1.05rem] font-bold leading-snug text-[#5f7085]">
              {practiceQuestion
                ? practiceQuestion.missingField === "operator"
                  ? "Isi operator yang hilang"
                  : "Isi angka yang hilang"
                : "Mulai untuk mendapatkan soal baru"}
            </p>
          </div>
          <div className="flex min-h-0 flex-1 flex-col justify-between rounded-[24px] border-[5px] border-accent bg-[#fffaf0] px-6 py-6 text-center practice-card">
            <div
              className={`flex flex-col items-center ${practiceQuestion ? "" : "is-empty"}`}
            >
              <div className="text-[0.95rem] font-extrabold uppercase text-danger">
                {practiceQuestion
                  ? practiceQuestion.missingField === "operator"
                    ? "Lengkapi operator"
                    : "Lengkapi angka"
                  : "Siap untuk mulai"}
              </div>
              {practiceQuestion ? (
                <div className="mt-3 flex flex-wrap items-center justify-center gap-2">
                  <div className="rounded-full border-[3px] border-[#d7eef5] bg-card-white px-3 py-1 text-[0.82rem] font-extrabold uppercase text-[#5f7085]">
                    Target:{" "}
                    {practiceQuestion.missingField === "operator"
                      ? "Operator"
                      : "Angka"}
                  </div>
                  <div className="rounded-full border-[3px] border-[#d7eef5] bg-card-white px-3 py-1 text-[0.82rem] font-extrabold uppercase text-[#5f7085]">1 Jawaban</div>
                </div>
              ) : null}
              <div className="mt-4 text-[2.45rem] font-extrabold leading-tight text-text-main">
                {practiceQuestion ? (
                  <div className="flex flex-nowrap items-center justify-center gap-1.5">
                    <span className="flex min-w-0 items-center justify-center border-0 bg-transparent px-1 py-0 text-[2rem] font-extrabold text-text-main practice-preview-box">
                      {practiceQuestion.missingField === "num1"
                        ? "?"
                        : practiceQuestion.num1}
                    </span>
                    <span className="flex items-center justify-center border-0 bg-transparent px-1 py-0 text-[2rem] font-extrabold practice-preview-box min-w-[30px] text-primary practice-preview-operator">
                      {practiceQuestion.missingField === "operator"
                        ? "?"
                        : practiceQuestion.operator}
                    </span>
                    <span className="flex min-w-0 items-center justify-center border-0 bg-transparent px-1 py-0 text-[2rem] font-extrabold text-text-main practice-preview-box">
                      {practiceQuestion.missingField === "num2"
                        ? "?"
                        : practiceQuestion.num2}
                    </span>
                    <span className="flex items-center justify-center border-0 bg-transparent px-1 py-0 text-[2rem] font-extrabold practice-preview-box min-w-[30px] text-primary practice-preview-equal">
                      =
                    </span>
                    <span className="flex min-w-0 items-center justify-center border-0 bg-transparent px-1 py-0 text-[2rem] font-extrabold practice-preview-box text-success practice-preview-result">
                      {practiceQuestion.result}
                    </span>
                  </div>
                ) : (
                  "Tekan mulai latihan"
                )}
              </div>
              {practiceQuestion ? (
                <div className="mt-4 max-w-[320px] text-[1rem] font-bold leading-snug text-[#5f7085]">
                  Tunjukkan jawaban yang hilang lalu tahan sampai terkunci
                  otomatis.
                </div>
              ) : (
                <div className="mt-4 max-w-[320px] text-[1rem] font-bold leading-snug text-[#5f7085]">
                  Soal akan muncul acak antara angka hilang dan operator hilang.
                </div>
              )}
            </div>
            {practiceStatus ? (
              <div
                className={`mt-4 rounded-[18px] border-4 bg-card-white px-5 py-4 text-[1rem] font-extrabold leading-snug practice-status ${practiceStatus.isCorrect ? "is-correct border-success text-success" : "is-wrong border-danger text-danger"}`}
              >
                {practiceStatus.message}
              </div>
            ) : null}
          </div>
          <button
            className="btn btn-lock flex w-full cursor-pointer self-center items-center justify-center rounded-[50px] border-4 border-[#04A87C] bg-success py-[15px] px-8 text-[1.5rem] font-extrabold leading-none uppercase text-card-white disabled:cursor-not-allowed disabled:opacity-50"
            type="button"
            onClick={practiceQuestion ? handleNextPractice : handleStartPractice}
          >
            {practiceQuestion ? "SOAL BARU" : "MULAI LATIHAN"}
          </button>
        </div>
      </div>

      <div className="flex w-[680px] shrink-0 flex-col items-center gap-5">
        <div className="flex h-[86px] w-full items-center justify-center rounded-[25px] border-[5px] border-primary bg-card-white px-12 text-center text-[2rem] font-extrabold text-primary instruction-panel">{instruction}</div>

        <div className="relative aspect-4/3 w-full overflow-hidden rounded-[30px] border-10 border-accent bg-[#1f2435] camera-card">
          <div className="absolute camera-media-layer">
            <video ref={videoRef} id="webcam" autoPlay playsInline className="absolute left-0 top-0 h-full w-full object-cover" />
            <canvas ref={canvasRef} id="output_canvas" className="absolute left-0 top-0 h-full w-full object-cover z-10" />
          </div>

          <div className="absolute right-5 top-5 z-20 rounded-[20px] border-4 border-danger bg-white/90 px-[25px] py-2.5 text-[4rem] font-extrabold leading-none text-danger transition-transform duration-200 detection-overlay">{currentDetection}</div>
          {autoLockCountdown ? (
            <div className="absolute bottom-5 left-1/2 z-20 flex h-[36px] min-w-[72px] -translate-x-1/2 items-center justify-center whitespace-nowrap rounded-[10px] border-[3px] border-primary bg-white/90 px-3 font-baloo text-[1.1rem] font-bold text-primary">
              {autoLockCountdown}s
            </div>
          ) : null}
          
          {availableCameras.length > 1 && (
            <div className="absolute bottom-5 right-5 z-20">
              <button
                type="button"
                onClick={() => setIsCameraDropdownOpen(!isCameraDropdownOpen)}
                className="flex h-[36px] max-w-[200px] cursor-pointer items-center justify-between gap-2 rounded-[10px] border-[3px] border-primary bg-white/90 px-3 font-baloo text-[0.95rem] font-bold text-primary transition-all hover:bg-white"
              >
                <span className="truncate">
                  {availableCameras.find((c) => c.deviceId === activeCameraId)?.label || "Select Camera"}
                </span>
                <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke="currentColor" className={`h-4 w-4 shrink-0 stroke-2 transition-transform ${isCameraDropdownOpen ? 'rotate-180' : ''}`}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M19 9l-7 7-7-7" />
                </svg>
              </button>

              {isCameraDropdownOpen && (
                <div className="absolute bottom-full right-0 mb-2 w-max max-w-[250px] overflow-hidden rounded-[15px] border-[3px] border-primary bg-white font-baloo shadow-lg">
                  {availableCameras.map((cam, idx) => (
                    <div
                      key={cam.deviceId}
                      onClick={() => {
                        handleSelectCamera(cam.deviceId);
                        setIsCameraDropdownOpen(false);
                      }}
                      className={`cursor-pointer px-4 py-2 text-[0.95rem] font-bold transition-colors hover:bg-primary hover:text-white ${
                        activeCameraId === cam.deviceId ? "bg-primary/10 text-primary" : "text-primary"
                      }`}
                    >
                      {cam.label || `Camera ${idx + 1}`}
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>

        <div className="mt-2.5 flex h-[142px] w-full flex-nowrap items-center justify-center gap-[15px] rounded-[30px] border-[6px] border-text-main bg-card-white px-[20px] equation-board">
          <div className="flex h-[90px] min-w-[80px] px-2 items-center justify-center rounded-[15px] text-[4rem] font-extrabold text-text-main">{equation.num1}</div>
          <div className="flex h-[90px] min-w-[50px] px-2 items-center justify-center rounded-[15px] text-[4rem] font-extrabold text-primary">{equation.operator || "?"}</div>
          <div className="flex h-[90px] min-w-[80px] px-2 items-center justify-center rounded-[15px] text-[4rem] font-extrabold text-text-main">{equation.num2 || "?"}</div>
          <div className="flex h-[90px] min-w-[50px] px-2 items-center justify-center rounded-[15px] text-[4rem] font-extrabold text-primary">=</div>
          <div
            className={`flex h-[90px] min-w-[100px] px-2 items-center justify-center rounded-[15px] text-[4rem] font-extrabold text-success ${isResultCelebrating ? "celebrate" : ""}`}
          >
            {equation.result}
          </div>
        </div>

        <div className="mt-2.5 flex w-full flex-nowrap justify-center gap-[15px]">
          <button
            className="btn btn-lock flex h-[72px] flex-1 cursor-pointer items-center justify-center rounded-[50px] border-4 border-[#04A87C] bg-success px-4 text-[1.25rem] font-extrabold uppercase text-card-white disabled:cursor-not-allowed disabled:opacity-50"
            type="button"
            onClick={handleLock}
            disabled={lockButton.disabled}
          >
            {lockButton.label}
          </button>
          <button
            className="btn btn-reset flex h-[72px] flex-1 cursor-pointer items-center justify-center rounded-[50px] border-4 border-[#C13354] bg-danger px-4 text-[1.25rem] font-extrabold uppercase text-card-white disabled:cursor-not-allowed disabled:opacity-50"
            type="button"
            onClick={handleReset}
            disabled={isResetDisabled}
          >
            RESET
          </button>
          <button
            className="btn btn-help flex h-[72px] flex-1 cursor-pointer items-center justify-center rounded-[50px] border-4 border-[#008AAD] bg-primary px-4 text-[1.25rem] font-extrabold uppercase text-card-white disabled:cursor-not-allowed disabled:opacity-50"
            type="button"
            onClick={() => setIsInstructionsOpen(true)}
            disabled={practiceQuestion !== null}
          >
            INSTRUKSI
          </button>
        </div>
      </div>

      <div className="flex w-[420px] shrink-0 items-stretch justify-start">
        <div className="flex h-[700px] w-full flex-col gap-4 rounded-[30px] bg-[#FFF0F5] p-[28px] history-panel">
          <div className="flex items-start justify-between gap-4">
            <div>
              <div className="mb-1 text-[0.95rem] font-extrabold uppercase text-danger">Riwayat</div>
              <h2 className="text-[2rem] font-extrabold text-danger">History Perhitungan</h2>
              <p className="mt-1 text-[0.98rem] font-bold leading-snug text-[#8f7281]">Semua perhitungan yang sudah selesai</p>
            </div>
            <div className="flex h-14 min-w-14 items-center justify-center rounded-[18px] border-4 border-card-white bg-danger text-[1.6rem] font-extrabold text-card-white history-count">{history.length}</div>
          </div>
          <div ref={historyListRef} className="min-w-0 flex flex-1 flex-col gap-3 overflow-y-auto pt-1 pr-2.5 pb-2 history-list">
            {history.length > 0 ? (
              history.map((item: CalculationHistoryItem, index: number) => (
                <div
                  className="flex min-h-[72px] min-w-0 w-full items-center gap-3 rounded-[18px] border-4 border-primary bg-card-white px-4 py-3 text-left text-[1.3rem] font-extrabold text-success history-item"
                  key={`${item.num1}-${item.operator}-${item.num2}-${item.result}-${index}`}
                >
                  <div className="flex h-10 min-w-10 items-center justify-center rounded-[10px] border-[3px] border-[#d7eef5] bg-[#eefbff] text-[0.9rem] font-extrabold text-primary">#{index + 1}</div>
                  <div className="min-w-0 flex-1 wrap-break-word leading-tight">
                    {item.num1} {item.operator} {item.num2} = {item.result}
                  </div>
                </div>
              ))
            ) : (
              <div className="flex flex-1 items-center justify-center rounded-[22px] border-4 border-dashed border-[#f4bfd0] bg-card-white px-5 py-6 text-center text-[1rem] font-bold leading-snug text-[#8f7281] history-empty">
                Belum ada riwayat. Selesaikan satu perhitungan untuk mulai mengisi panel ini.
              </div>
            )}
          </div>
          <button
            id="btnClearHistory"
            className="btn btn-clear-history mt-auto flex w-max cursor-pointer items-center justify-center self-center rounded-[50px] border-4 border-[#E5B232] bg-accent px-8 py-3 text-[1.22rem] font-extrabold leading-none uppercase text-card-white disabled:cursor-not-allowed disabled:opacity-50"
            type="button"
            disabled={history.length === 0}
            onClick={() => setHistory([])}
          >
            Hapus Riwayat
          </button>
        </div>
      </div>

      {isInstructionsOpen ? (
        <div
          aria-modal="true"
          className="fixed inset-0 z-50 flex items-center justify-center bg-text-main/45 p-5"
          role="dialog"
        >
          <div className="flex max-h-[88vh] w-full max-w-[760px] flex-col gap-5 overflow-hidden rounded-[30px] border-[6px] border-primary bg-card-white p-6 text-text-main instruction-modal">
            <div className="flex items-center justify-between gap-4 border-b-4 border-dashed border-accent pb-4">
              <h2 className="text-[2rem] font-extrabold text-primary">Instruksi Penggunaan</h2>
              <button
                aria-label="Tutup instruksi"
                className="flex h-12 w-12 shrink-0 cursor-pointer items-center justify-center rounded-full border-4 border-danger bg-danger text-[1.8rem] font-extrabold leading-none text-card-white instruction-modal-close"
                type="button"
                onClick={() => setIsInstructionsOpen(false)}
              >
                x
              </button>
            </div>

            <div className="flex flex-col gap-5 overflow-y-auto pr-2">
              {instructionSections.map((section) => (
                <section className="border-b-0 pb-0" key={section.title}>
                  <h3 className="mb-2 text-[1.5rem] font-extrabold text-danger">{section.title}</h3>
                  <ul className="ml-6 list-disc space-y-2 text-[1.15rem] font-bold leading-snug">
                    {section.items.map((item: string) => (
                      <li key={item}>{item}</li>
                    ))}
                  </ul>
                </section>
              ))}
            </div>

            <button
              className="btn btn-lock flex cursor-pointer self-center items-center justify-center rounded-[50px] border-4 border-[#04A87C] bg-success px-12 py-[15px] text-[1.8rem] font-extrabold leading-none uppercase text-card-white disabled:cursor-not-allowed disabled:opacity-50"
              onClick={() => setIsInstructionsOpen(false)}
              type="button"
              aria-label="Tutup instruksi"
            >
              MULAI
            </button>
          </div>
        </div>
      ) : null}


    </div>
  );
}

export default App;
