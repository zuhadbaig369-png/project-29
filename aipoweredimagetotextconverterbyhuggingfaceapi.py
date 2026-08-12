from config import HF_API_KEY
import requests, base64, os, re
from PIL import Image
from colorama import init, Fore, Style

init(autoreset=True)

URL = "https://router.huggingface.co/v1/chat/completions"
MODELS_URL = "https://router.huggingface.co/v1/models"

HEADERS = {
    "Authorization": f"Bearer {HF_API_KEY}",
    "Content-Type": "application/json"
}

def _data_url(path):
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()

    ext = os.path.splitext(path)[1].lower()
    mime = "image/png" if ext == ".png" else "image/jpeg"

    return f"data:{mime};base64,{data}"

def get_models():
    try:
        r = requests.get(MODELS_URL, headers=HEADERS, timeout=30)

        if r.status_code != 200:
            return None, r.text

        return r.json().get("data", []), None

    except Exception as e:
        return None, str(e)

def get_vision_model():
    models, err = get_models()

    if err:
        return None, err

    preferred = [
        "Qwen/Qwen2.5-VL-3B-Instruct",
        "zai-org/GLM-4.5V",
        "microsoft/Phi-3.5-vision-instruct",
        "meta-llama/Llama-3.2-11B-Vision-Instruct"
    ]

    available = {}

    for model in models:
        name = model.get("id", "")
        modalities = (
            model.get("architecture", {})
            .get("input_modalities", [])
        )

        if "image" in modalities:
            available[name] = model

    for name in preferred:
        if name in available:
            return name, None

    if available:
        return next(iter(available)), None

    return None, "No vision model is enabled for your account."

def get_text_model():
    models, err = get_models()

    if err:
        return None, err

    preferred = [
        "Qwen/Qwen2.5-7B-Instruct",
        "google/gemma-2-2b-it",
        "openai/gpt-oss-120b"
    ]

    available = {
        m.get("id"): m
        for m in models
    }

    for name in preferred:
        if name in available:
            return name, None

    for name, model in available.items():
        modalities = (
            model.get("architecture", {})
            .get("input_modalities", [])
        )

        if "text" in modalities and name:
            return name, None

    return None, "No text model is enabled for your account."

def query(model, messages, tokens=100):
    try:
        r = requests.post(
            URL,
            headers=HEADERS,
            json={
                "model": model,
                "messages": messages,
                "max_tokens": tokens,
                "temperature": 0.2
            },
            timeout=120
        )

        if r.status_code != 200:
            try:
                msg = r.json().get("error", {}).get(
                    "message", r.text
                )
            except:
                msg = r.text

            return None, msg

        return (
            r.json()["choices"][0]["message"]["content"].strip(),
            None
        )

    except Exception as e:
        return None, str(e)

def caption(path, model):
    messages = [{
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": "Describe this image in one complete sentence."
            },
            {
                "type": "image_url",
                "image_url": {
                    "url": _data_url(path)
                }
            }
        ]
    }]

    return query(model, messages, 100)

def description(caption_text, model):
    prompt = (
        "Rewrite this caption as exactly 30 words. "
        "Use one complete sentence. No title or extra text.\n\n"
        + caption_text
    )

    for _ in range(3):
        result, err = query(
            model,
            [{"role": "user", "content": prompt}],
            80
        )

        if not err:
            result = re.sub(r"\s+", " ", result).strip()

            if len(re.findall(r"\b[\w'-]+\b", result)) == 30:
                return result, None

    return None, "Could not generate exactly 30 words."

def main():
    path = input("Enter image path: ").strip()

    if not os.path.isfile(path):
        print(f"{Fore.RED}❌ File not found.")
        return

    try:
        Image.open(path).verify()
    except:
        print(f"{Fore.RED}❌ Invalid image.")
        return

    vision_model, err = get_vision_model()

    if err:
        print(f"{Fore.RED}❌ {err}")
        return

    text_model, err = get_text_model()

    if err:
        print(f"{Fore.RED}❌ {err}")
        return

    print(f"{Fore.YELLOW}🖼️ Generating caption...")
    cap, err = caption(path, vision_model)

    if err:
        print(f"{Fore.RED}❌ {err}")
        return

    print(f"{Fore.GREEN}📝 Caption: {cap}")

    answer = input(
        f"{Fore.CYAN}Want a longer version? (y/n): "
    ).strip().lower()

    if answer not in ("y", "yes"):
        return

    print(f"{Fore.YELLOW}⏳ Generating 30-word description...")
    result, err = description(cap, text_model)

    if err:
        print(f"{Fore.RED}❌ {err}")
    else:
        print(f"{Fore.GREEN}✅ Description: {result}")

if __name__ == "__main__":
    main()