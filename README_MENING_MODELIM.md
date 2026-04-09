# Mening Lokal Modelim

Bu loyiha faqat lokal ishlaydi:
- matn uchun `llama.cpp`
- rasm uchun `stable-diffusion.cpp`

Ha, `ui_beta` aynan shu papkadagi GitHub open-source kodlaridan build qilingan binarlarni ishlatadi:
- `/app/llama.cpp/build/bin/llama-cli`
- `/app/stable-diffusion.cpp/build/bin/sd-cli`

Tashqi API (OpenAI, va boshqalar) ishlatilmaydi.
Shuningdek, `mening_modelim.py` tashqi model yuklash flag'larini bloklaydi (`--hf-repo`, `--model-url` va shu kabi).

## 1) Build qilish

```bash
python3 mening_modelim.py build --target all
```

Yoki alohida:

```bash
python3 mening_modelim.py build --target llama
python3 mening_modelim.py build --target sd
```

## 2) Config yaratish

```bash
python3 mening_modelim.py init-config
```

`my_model_config.json` ichida model yo'llarini o'zingiznikiga almashtiring.

Model fayllarni joylash (sizning o'zingizniki):

```bash
mkdir -p models/llm models/image
cp /PATH/TO/SIZNING_LLM.gguf models/llm/
cp /PATH/TO/SIZNING_IMAGE.safetensors models/image/
```

Agar `models/` ga yozishda `Permission denied` bo'lsa:

```bash
sudo chown -R $USER:$USER models outputs
```

Izoh:
- `models/llm` bo'sh bo'lsa chat LLM ishlamaydi, lekin KB (knowledge base) bo'lsa javob KB dan keladi.
- `models/image` bo'sh bo'lsa real image ishlamaydi, `ui_beta` fallback SVG qaytaradi.
- Agar config ichida `your_model...` qolsa ham, papkada real model bo'lsa runner uni avtomatik topib oladi.

## 3) Tekshirish

```bash
python3 mening_modelim.py doctor
```

## 4) Chat ishlatish

```bash
python3 mening_modelim.py chat \
  --model models/llm/your_model.gguf \
  --prompt "Salom, o'zingni tanishtir"
```

## 5) Rasm yaratish

```bash
python3 mening_modelim.py image \
  --model models/image/your_image_model.safetensors \
  --prompt "cyberpunk city at night, ultra detailed" \
  --output outputs/city.png
```

## 6) Interaktiv rejim (chat + /img)

```bash
python3 mening_modelim.py studio \
  --llm-model models/llm/your_model.gguf \
  --image-model models/image/your_image_model.safetensors
```

Ichida:
- oddiy matn yozsangiz chat qiladi
- `/img a red sports car in rain` yozsangiz rasm yaratadi
- `/exit` bilan chiqasiz

## 7) Docker (web server bilan)

`docker-compose.yml` default holatda web serverni ishga tushiradi (`site_server.py`) va `8088` portni hostga ochadi.
Shuningdek `ui_beta_entrypoint.py` start paytida modelni avtomatik qidiradi:
- avval `/app/models/llm` va `/app/models/image`
- topilmasa host home ichidan (`Downloads`, `Desktop`, `Documents`, `.cache/huggingface/hub`) qidirib autolink qiladi
- Agar `kb_data/` ichida katta matn fayllar bo'lsa, birinchi startda avtomatik KB index (`/app/kb/kb.sqlite`) quradi

Build:

```bash
docker compose build
```

Tekshirish:

```bash
docker compose run --rm --entrypoint python3 mening-modelim /app/mening_modelim.py doctor
```

Web UI ni ishga tushirish:

```bash
docker compose up -d
docker compose logs -f
```

Agar model yo'li aniq bo'lsa, bitta komandada ishga tushirish:

```bash
cd /home/azam/Desktop/ai_1
WEBAPP_LLM_MODEL=/host_home/PATH/TO/SIZNING_LLM.gguf \
WEBAPP_IMAGE_MODEL=/host_home/PATH/TO/SIZNING_IMAGE.safetensors \
docker compose up -d
```

Muhim: `/host_home/...` bu sizning hostdagi `/home/azam/...` ga mos keladi.

Doimiy qilish uchun (`docker compose up -d` ni oddiy ishlatish):

```bash
cd /home/azam/Desktop/ai_1
cp .env.example .env
# .env ichida model yo'llarni bir marta to'g'rilang
docker compose up -d
```

Modelsiz ishlash (KB bilan), bir marta katta ma'lumot yuklash:

```bash
cd /home/azam/Desktop/ai_1
mkdir -p kb_data
# kb_data ichiga katta matnlar (txt/md/json/csv/html/xml) tashlang
docker compose up -d
```

Bir marta index bo'lgach, keyingi safar model bo'lmasa ham chat KB dan javob beradi.
Default limit: `UI_BETA_KB_MAX_BYTES=5368709120` (5 GB).
Container memory limiti: `8g`.

Brauzer:

```text
http://127.0.0.1:8088
```

CLI orqali interaktiv studio:

```bash
docker compose run --rm --entrypoint python3 mening-modelim /app/mening_modelim.py studio \
  --llm-model /app/models/llm/your_model.gguf \
  --image-model /app/models/image/your_image_model.safetensors
```

Bir martalik chat:

```bash
docker compose run --rm --entrypoint python3 mening-modelim /app/mening_modelim.py chat \
  --model /app/models/llm/your_model.gguf \
  --prompt "Salom"
```

Rasm:

```bash
docker compose run --rm --entrypoint python3 mening-modelim /app/mening_modelim.py image \
  --model /app/models/image/your_image_model.safetensors \
  --prompt "a cat in cyberpunk city" \
  --output /app/outputs/cat.png
```

## 8) Lokal sayt (dizayn + test)

Web UI ni lokalda ishga tushirish:

```bash
python3 site_server.py --host 127.0.0.1 --port 8088
```

Brauzer:

```text
http://127.0.0.1:8088
```

UI nomi: `ui_beta`

UI backend endpointlar:
- `POST /api/chat` -> `mening_modelim.py chat` ni chaqiradi
- `POST /api/image` -> `mening_modelim.py image` ni chaqiradi
- `GET /api/info` -> model manbasi va yo'llarni ko'rsatadi

Ma'lumot qayerdan olinadi:
- Chat ma'lumoti: `LLM bo'lsa` -> lokal `.gguf` modeldan; `LLM bo'lmasa` -> lokal KB (`kb/kb.sqlite`) dan
- Image ma'lumoti: `Image model bo'lsa` -> lokal modeldan; bo'lmasa fallback SVG
- Konfiguratsiya: `my_model_config.json`
- Tashqi model download flaglari bloklangan (`--hf-repo`, `--model-url` va boshqalar)
