import dotenv from 'dotenv';
import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { createServer as createViteServer } from 'vite';
import type { ChatApiResponse, CrisisLevel, EmotionType, LanguageMode } from './src/types';
import { getGeminiClient } from './server/gemini';
import {
  getPrevalenceData,
  getPrevalenceEntities,
  getPrevalenceRankings,
  isValidDisorder,
} from './server/prevalence';
import {
  detectCrisisSignals,
  getCategories,
  getRecordsByIds,
  loadDataset,
  retrieveKnowledge,
} from './server/rag';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const CRISIS_RANK: Record<CrisisLevel, number> = {
  none: 0,
  moderate: 1,
  high: 2,
  emergency: 3,
};

const VALID_EMOTIONS: EmotionType[] = [
  'sadness',
  'anxiety',
  'stress',
  'anger',
  'happiness',
  'fear',
  'calm',
];

const CHAT_RESPONSE_SCHEMA = {
  type: 'object',
  properties: {
    reply: {
      type: 'string',
      description:
        'Warm, empathetic, non-judgmental response strictly in the requested language (en, hi in Devanagari script, or hinglish in Roman script). Grounded in retrieved MHGuidebook excerpts without fabricating diagnoses or medication advice.',
    },
    emotion: {
      type: 'string',
      enum: VALID_EMOTIONS,
      description: 'Primary detected emotion in the user message.',
    },
    emotionConfidence: {
      type: 'number',
      description: 'Confidence score between 0 and 1 for the primary emotion.',
    },
    secondaryEmotions: {
      type: 'array',
      items: {
        type: 'string',
        enum: VALID_EMOTIONS,
      },
      description: 'Up to 2 secondary emotions present.',
    },
    crisisLevel: {
      type: 'string',
      enum: ['none', 'moderate', 'high', 'emergency'],
      description:
        'Risk level. Use emergency for imminent suicide plan/means or severe alcohol withdrawal. Use high for suicidal ideation, self-harm thoughts, or acute violence/danger. Use moderate for intense distress needing gentle referral check-in. Otherwise none.',
    },
    crisisReason: {
      type: 'string',
      description: 'Brief plain-language reason if crisisLevel is not none, else empty string.',
    },
    suggestedCoping: {
      type: 'array',
      items: { type: 'string' },
      description:
        '2 to 3 concise, practical coping, grounding, breathing (e.g., paced 3-3 breathing), mindfulness, or sleep hygiene steps tailored to the user message and language. Empty array when crisisLevel is emergency.',
    },
    followUpQuestions: {
      type: 'array',
      items: { type: 'string' },
      description:
        '1 to 3 gentle, optional follow-up questions in the requested language inspired by the MHGuidebook excerpts.',
    },
  },
  required: [
    'reply',
    'emotion',
    'emotionConfidence',
    'secondaryEmotions',
    'crisisLevel',
    'crisisReason',
    'suggestedCoping',
    'followUpQuestions',
  ],
};

function languageInstruction(lang: LanguageMode): string {
  if (lang === 'hi') {
    return 'Respond strictly in natural, warm, respectful Hindi written in Devanagari script (हिंदी). Keep helpline numbers (14416, 112) in standard digits.';
  }
  if (lang === 'hinglish') {
    return 'Respond strictly in natural, warm, everyday Hinglish (Hindi mixed naturally with English written in Roman/Latin script, e.g., "Main samajh sakta hoon ki yeh kaafi heavy lag raha hai").';
  }
  return 'Respond strictly in clear, warm, empathetic English.';
}

async function createApp() {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({ status: 'ok' });
  });

  app.get('/api/knowledge', async (req, res) => {
    try {
      const q = typeof req.query.q === 'string' ? req.query.q : '';
      const category = typeof req.query.category === 'string' ? req.query.category : 'all';
      const dataset = loadDataset();
      const limit = q.trim() ? 10 : dataset.records.length;
      const result = await retrieveKnowledge(q, limit, category);
      res.json({
        datasetName: dataset.dataset_name,
        version: dataset.version,
        sourceNote: dataset.source_note,
        totalCount: dataset.records.length,
        categories: getCategories(),
        retrievalMode: result.retrievalMode,
        records: result.records,
      });
    } catch (error) {
      console.error('Knowledge retrieval error:', error);
      res.status(500).json({ error: 'Unable to retrieve guidebook entries.' });
    }
  });

  app.get('/api/prevalence/entities', (_req, res) => {
    try {
      res.json(getPrevalenceEntities());
    } catch (error) {
      console.error('Prevalence entities error:', error);
      res.status(500).json({ error: 'Unable to load prevalence entities.' });
    }
  });

  app.get('/api/prevalence/data', (req, res) => {
    try {
      const rawEntities =
        typeof req.query.entities === 'string' ? req.query.entities : 'India,World';
      const entities = rawEntities
        .split(',')
        .map((e) => e.trim())
        .filter(Boolean);
      const startYear = Number.parseInt(String(req.query.startYear ?? '1990'), 10);
      const endYear = Number.parseInt(String(req.query.endYear ?? '2019'), 10);
      res.json(getPrevalenceData(entities, startYear, endYear));
    } catch (error) {
      console.error('Prevalence data error:', error);
      res.status(500).json({ error: 'Unable to load prevalence time series.' });
    }
  });

  app.get('/api/prevalence/rankings', (req, res) => {
    try {
      const disorderParam = String(req.query.disorder ?? 'depressive');
      const disorder = isValidDisorder(disorderParam) ? disorderParam : 'depressive';
      const year = Number.parseInt(String(req.query.year ?? '2019'), 10);
      const limit = Number.parseInt(String(req.query.limit ?? '12'), 10);
      res.json(getPrevalenceRankings(disorder, year, limit));
    } catch (error) {
      console.error('Prevalence rankings error:', error);
      res.status(500).json({ error: 'Unable to load prevalence rankings.' });
    }
  });

  app.post('/api/chat', async (req, res) => {
    try {
      const message = typeof req.body?.message === 'string' ? req.body.message.trim() : '';
      const language: LanguageMode =
        req.body?.language === 'hi' || req.body?.language === 'hinglish'
          ? req.body.language
          : 'en';
      const rawHistory = Array.isArray(req.body?.history) ? req.body.history : [];

      if (!message) {
        res.status(400).json({ error: 'Message cannot be empty.' });
        return;
      }

      if (message.length > 4000) {
        res.status(400).json({ error: 'Message is too long. Please keep it under 4000 characters.' });
        return;
      }

      const deterministicCrisis = detectCrisisSignals(message);
      const retrieval = await retrieveKnowledge(message, 4);

      const pinnedCrisisSources =
        deterministicCrisis.matchedRecordIds.length > 0
          ? getRecordsByIds(deterministicCrisis.matchedRecordIds)
          : [];

      const mergedMap = new Map<string, typeof retrieval.records[number]>();
      for (const s of [...pinnedCrisisSources, ...retrieval.records]) {
        if (!mergedMap.has(s.id)) mergedMap.set(s.id, s);
      }
      const sources = Array.from(mergedMap.values()).slice(0, 4);

      const groundedContext = sources
        .map(
          (s) =>
            `[${s.id}] (${s.category}) Q: ${s.question}\nGuidance: ${s.answer}\nSafety note: ${s.safety}\nSource: ${s.source}`,
        )
        .join('\n\n');

      const recentHistory = rawHistory
        .slice(-8)
        .filter(
          (h: unknown): h is { role: string; content: string } =>
            typeof h === 'object' &&
            h !== null &&
            typeof (h as { role?: unknown }).role === 'string' &&
            typeof (h as { content?: unknown }).content === 'string',
        )
        .map(
          (h: { role: string; content: string }) =>
            `${h.role === 'assistant' ? 'MindCare' : 'User'}: ${h.content.slice(0, 800)}`,
        )
        .join('\n');

      const systemInstruction = `You are MindCare AI, a calm, empathetic, culturally respectful mental wellness companion.

CORE RULES (strict):
1. ${languageInstruction(language)}
2. You are grounded in curated concepts from Pamela Smith (2014), "Mental Health Care in Settings Where Mental Health Resources Are Limited" (MHGuidebook). Use the retrieved context below faithfully.
3. NEVER diagnose any mental illness or tell the user they have a disorder (MC020).
4. NEVER prescribe, recommend, dose, or advise starting/stopping/changing medication (MC021).
5. Always detect the primary emotion from: sadness, anxiety, stress, anger, happiness, fear, calm.
6. Provide gentle stress management, mindfulness, paced breathing (e.g., 3-3 breathing from MC007), or sleep hygiene tips when appropriate and safe.
7. CRISIS SAFETY (MC013, MC014, MC015, MC011): If the user expresses suicidal thoughts, self-harm, severe agitation/aggression, or acute alcohol withdrawal (shaking + confusion), STOP routine chatbot flow. Express immediate care, ask directly about present safety/trusted person nearby, strongly encourage calling India's free 24x7 Tele-MANAS helpline (14416 or 1-800-891-4416) and emergency services (112) or going to the nearest emergency department. Do not offer a substitute self-help plan in place of emergency help when crisisLevel is emergency.
8. Respect cultural beliefs and privacy without judgment (MC017). Do not pressure users to share trauma details (MC009).
9. Keep responses warm, clear, concise (typically 2-4 short paragraphs max), and human-centered — no robotic headers or walls of text.

${
  deterministicCrisis.level !== 'none'
    ? `SAFETY ALERT: Automated safety screening flagged "${deterministicCrisis.level}" risk (${deterministicCrisis.reason}). Treat this as top priority and include Tele-MANAS (14416 / 1-800-891-4416) and Emergency (112).`
    : ''
}`;

      const userPrompt = `Retrieved MHGuidebook Context:
${groundedContext}

${recentHistory ? `Recent Conversation:\n${recentHistory}\n\n` : ''}Current User Message (${language}):
${message}

Respond as a structured JSON object matching the required schema.`;

      const ai = getGeminiClient();
      const interaction = await ai.interactions.create({
        model: 'gemini-helium',
        input: userPrompt,
        system_instruction: systemInstruction,
        store: false,
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema: CHAT_RESPONSE_SCHEMA,
        },
      });

      const rawText = interaction.output_text ?? '';
      if (!rawText) {
        res.status(502).json({ error: 'Received an empty response from MindCare AI.' });
        return;
      }

      let parsed: Partial<ChatApiResponse>;
      try {
        parsed = JSON.parse(rawText) as Partial<ChatApiResponse>;
      } catch {
        res.status(502).json({ error: 'Model returned an unreadable response format.' });
        return;
      }

      const modelEmotion = VALID_EMOTIONS.includes(parsed.emotion as EmotionType)
        ? (parsed.emotion as EmotionType)
        : 'calm';

      const modelCrisis: CrisisLevel =
        parsed.crisisLevel && parsed.crisisLevel in CRISIS_RANK
          ? parsed.crisisLevel
          : 'none';

      const finalCrisis: CrisisLevel =
        CRISIS_RANK[deterministicCrisis.level] >= CRISIS_RANK[modelCrisis]
          ? deterministicCrisis.level
          : modelCrisis;

      const finalReason =
        CRISIS_RANK[deterministicCrisis.level] >= CRISIS_RANK[modelCrisis] &&
        deterministicCrisis.reason
          ? deterministicCrisis.reason
          : (parsed.crisisReason ?? '');

      const secondaryEmotions = Array.isArray(parsed.secondaryEmotions)
        ? parsed.secondaryEmotions
            .filter(
              (e): e is EmotionType =>
                VALID_EMOTIONS.includes(e as EmotionType) && e !== modelEmotion,
            )
            .slice(0, 2)
        : [];

      const responsePayload: ChatApiResponse = {
        reply:
          typeof parsed.reply === 'string' && parsed.reply.trim()
            ? parsed.reply.trim()
            : 'I am here with you. Could you share a little more about what feels hardest right now?',
        emotion: modelEmotion,
        emotionConfidence:
          typeof parsed.emotionConfidence === 'number'
            ? Math.max(0, Math.min(1, parsed.emotionConfidence))
            : 0.75,
        secondaryEmotions,
        crisisLevel: finalCrisis,
        crisisReason: finalReason,
        suggestedCoping:
          finalCrisis === 'emergency'
            ? []
            : Array.isArray(parsed.suggestedCoping)
              ? parsed.suggestedCoping
                  .filter((c): c is string => typeof c === 'string' && c.trim().length > 0)
                  .slice(0, 3)
              : [],
        followUpQuestions: Array.isArray(parsed.followUpQuestions)
          ? parsed.followUpQuestions
              .filter((q): q is string => typeof q === 'string' && q.trim().length > 0)
              .slice(0, 3)
          : [],
        sources,
        retrievalMode: retrieval.retrievalMode,
      };

      res.json(responsePayload);
    } catch (error) {
      const errMessage =
        error instanceof Error ? error.message : 'Unable to generate a response right now.';
      console.error('Chat API error:', error);
      const status = errMessage.includes('GEMINI_API_KEY') ? 503 : 500;
      res.status(status).json({ error: errMessage });
    }
  });

  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  const port = Number.parseInt(process.env.PORT ?? '3000', 10);
  app.listen(port, '0.0.0.0', () => {
    console.log(`MindCare AI server listening on http://localhost:${port}`);
  });
}

createApp();
