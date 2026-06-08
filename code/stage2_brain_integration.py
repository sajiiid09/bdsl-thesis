import sys, os

from pathlib import Path

BRAIN_ROOT = r'C:/Users/T2430397/Downloads/Emotion-Integrated-Sign-Interpretation-model-main/Emotion-Integrated-Sign-Interpretation-model-main'

sys.path.insert(0, BRAIN_ROOT)

from dotenv import load_dotenv

load_dotenv(Path(BRAIN_ROOT) / '.env')

if os.getenv('GEMINI_API_KEY') or os.getenv('GOOGLE_API_KEY'):

    os.environ['BRAIN_USE_GEMINI'] = 'true'

from brain import respond_from_list, load_config

from brain.types import BrainOutput

def interpret_signs(predicted_words: list, predicted_emotion: str) -> dict:

    """Convert SignNetV2 predictions to natural Bengali sentence via Gemini."""

    tokens = predicted_words + [predicted_emotion]

    output: BrainOutput = respond_from_list(tokens)

    return {

        'response_bn': output.response_bn,

        'resolved_emotion': output.resolved_emotion,

        'status': output.status,

        'latency_ms': output.latency_ms,

    }

def run_demo():

    cfg = load_config()

    print('=== BdSL Thesis - Stage 2 LLM Integration Demo ===')

    print(f'Model: {cfg.model_name}')

    print(f'Gemini enabled: {cfg.use_gemini}')

    print()

    test_cases = [

        (['নাম', 'কি'], 'question'),

        (['ভালো'], 'neutral'),

        (['দুঃখ'], 'sad'),

        (['না'], 'negation'),

        (['খুশি'], 'happy'),

        (['বিজ্ঞান', 'কি'], 'question'),

        (['আমি', 'ভালো', 'না'], 'negation'),

    ]

    for words, emotion in test_cases:

        print(f'Signs:      {words}')

        print(f'Expression: {emotion}')

        result = interpret_signs(words, emotion)

        print(f'Bengali:    {result["response_bn"]}')

        print(f'Status:     {result["status"]} | {result["latency_ms"]}ms')

        print()

if __name__ == '__main__':

    run_demo()
