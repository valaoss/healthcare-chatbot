"""User-interface texts in Turkish and English."""

TEXT = {
    "tr": {
        "title": "Semptom Ön Değerlendirme Asistanı",
        "subtitle": "Yapay zekâ destekli ilk değerlendirme (ön tarama) sohbet botu",
        "disclaimer": "⚠️ Bu bir tıbbi teşhis aracı değildir. Sonuçlar yalnızca bilgilendirme amaçlıdır; "
                      "kesin tanı ve tedavi için bir sağlık profesyoneline başvurun. Acil durumda 112'yi arayın.",
        "language": "Dil / Language",
        "new": "Yeni değerlendirme",
        "hero": "Bugün nasıl hissediyorsunuz?",
        "hero_sub": "Birkaç soruda ön değerlendirme.",
        "note": "Tıbbi teşhis değildir · Acil durumda 112",
        "finish": "Sonucu göster",
        "greeting": "Merhaba! Ben bir ön değerlendirme asistanıyım. Lütfen şikâyetinizi kısaca anlatın "
                    "(ör. \"3 gündür boğazım ağrıyor ve ateşim var\").",
        "input": "Şikâyetinizi yazın veya konuşun",
        "thinking": "Düşünüyorum...",
        "analyzing": "Değerlendirme hazırlanıyor...",
        "emergency_title": "Hemen 112'yi arayın",
        "emergency_body": "Yazdıklarınızda acil olabilecek belirtiler tespit edildi: **{flags}**. "
                          "Lütfen beklemeden 112 Acil Çağrı Merkezi'ni arayın veya en yakın acil servise gidin. "
                          "Bu uyarı kural tabanlıdır ve yapay zekâdan bağımsızdır.",
        "emergency_chat": "Bu belirtiler acil olabilir. **Lütfen hemen 112'yi arayın** veya en yakın acil "
                          "servise gidin. Yalnız iseniz kapıyı açık bırakın ve yanınıza birini çağırın. "
                          "İsterseniz aşağıdaki butonla bir özet oluşturabilirsiniz.",
        "ready_hint": "Yeterli bilgi toplandı. Sonucu görmek için aşağıdaki butona basın.",
        "result": "Ön Değerlendirme Sonucu",
        "summary": "Özet",
        "conditions": "Olası durumlar (teşhis değildir)",
        "key_findings": "Bildirilen bulgular",
        "negative_findings": "Olmadığı belirtilenler",
        "missing_information": "Eksik bilgiler",
        "supporting": "Destekleyen",
        "against": "Uymayan / eksik",
        "serious": "Dışlanması gereken ciddi durumlar",
        "tests": "Doktorun isteyebileceği tetkikler",
        "details": "Klinik ayrıntılar",
        "urgency": "Aciliyet",
        "department": "Önerilen bölüm",
        "home_care": "Evde dikkat edilecekler",
        "warning_signs": "Şu durumlarda hemen doktora başvurun",
        "likelihood": {"low": "düşük", "medium": "orta", "high": "yüksek"},
        "download_pdf": "PDF indir",
        "download_txt": "Metin indir",
        "no_key": "GEMINI_API_KEY bulunamadı. `.env` dosyasına ücretsiz Google AI Studio anahtarınızı ekleyin "
                  "(https://aistudio.google.com/apikey). Kırmızı bayrak kontrolü anahtarsız da çalışır.",
        "llm_error": "Yapay zekâ servisine ulaşılamadı: {err}",
        "quota": "Ücretsiz Gemini günlük kullanım kotası doldu (tüm yedek modeller denendi). Kota her gün "
                 "sıfırlanır; yarın tekrar deneyin veya `.env` dosyasına başka bir API anahtarı yazın. "
                 "Kırmızı bayrak (112) kontrolü kotadan bağımsız çalışmaya devam eder.",
        "generated": "Oluşturulma",
        "voice_reply": "Cevapları sesli oku",
        "transcribing": "Ses yazıya çevriliyor...",
        "voice_empty": "Ses anlaşılamadı. Lütfen tekrar kaydedin veya yazın.",
        "voice_error": "Ses yazıya çevrilemedi (ücretsiz Gemini kotası dolmuş olabilir). Lütfen yazarak devam edin.",
        "red_flags": "Tespit edilen kırmızı bayraklar",
    },
    "en": {
        "title": "Symptom Pre-Assessment Assistant",
        "subtitle": "AI-powered initial screening (triage) chatbot",
        "disclaimer": "⚠️ This is not a medical diagnosis tool. Results are for information only; "
                      "consult a healthcare professional for diagnosis and treatment. In an emergency call 112.",
        "language": "Dil / Language",
        "new": "New assessment",
        "hero": "How are you feeling today?",
        "hero_sub": "A pre-assessment in a few questions.",
        "note": "Not a medical diagnosis · In an emergency call 112",
        "finish": "Show result",
        "greeting": "Hello! I am a pre-assessment assistant. Please briefly describe your complaint "
                    "(e.g. \"My throat has been sore for 3 days and I have a fever\").",
        "input": "Type or speak your complaint",
        "thinking": "Thinking...",
        "analyzing": "Preparing assessment...",
        "emergency_title": "Call 112 now",
        "emergency_body": "Possible emergency symptoms were detected in your message: **{flags}**. "
                          "Please call 112 (emergency services) immediately or go to the nearest emergency "
                          "department. This warning is rule-based and independent of the AI.",
        "emergency_chat": "These symptoms may be an emergency. **Please call 112 right now** or go to the "
                          "nearest emergency department. If you are alone, unlock the door and call someone "
                          "to be with you. You can create a summary with the button below.",
        "ready_hint": "Enough information has been collected. Press the button below to see the result.",
        "result": "Pre-Assessment Result",
        "summary": "Summary",
        "conditions": "Possible conditions (not a diagnosis)",
        "key_findings": "Reported findings",
        "negative_findings": "Reported as absent",
        "missing_information": "Missing information",
        "supporting": "Supports",
        "against": "Against / missing",
        "serious": "Serious conditions to exclude",
        "tests": "Tests a doctor may order",
        "details": "Clinical details",
        "urgency": "Urgency",
        "department": "Suggested department",
        "home_care": "Things to watch at home",
        "warning_signs": "Seek medical help immediately if",
        "likelihood": {"low": "low", "medium": "medium", "high": "high"},
        "download_pdf": "Download PDF",
        "download_txt": "Download text",
        "no_key": "GEMINI_API_KEY not found. Add your free Google AI Studio key to the `.env` file "
                  "(https://aistudio.google.com/apikey). The red-flag check works without a key.",
        "llm_error": "Could not reach the AI service: {err}",
        "quota": "The free Gemini daily quota is used up (all fallback models were tried). The quota resets "
                 "every day; try again tomorrow or put another API key in the `.env` file. "
                 "The red-flag (112) check keeps working without the AI.",
        "generated": "Generated",
        "voice_reply": "Read answers aloud",
        "transcribing": "Transcribing your voice...",
        "voice_empty": "Could not understand the recording. Please record again or type.",
        "voice_error": "Could not transcribe the recording (the free Gemini quota may be used up). Please type instead.",
        "red_flags": "Detected red flags",
    },
}

URGENCY = {
    "EMERGENCY":  {"tr": "Acil",                    "en": "Emergency",                  "color": "#d32f2f", "icon": "🚨"},
    "DOCTOR_24H": {"tr": "24 saat içinde doktor",   "en": "See a doctor within 24 h",   "color": "#f57c00", "icon": "⏱️"},
    "ROUTINE":    {"tr": "Rutin randevu",           "en": "Routine appointment",        "color": "#1976d2", "icon": "📅"},
    "HOME_CARE":  {"tr": "Evde bakım",              "en": "Home care",                  "color": "#388e3c", "icon": "🏠"},
}

RED_FLAG_LABELS = {
    "chest_pain":    {"tr": "göğüs ağrısı",            "en": "chest pain"},
    "breathing":     {"tr": "nefes darlığı",           "en": "shortness of breath"},
    "consciousness": {"tr": "bilinç kaybı / bayılma",  "en": "loss of consciousness / fainting"},
    "stroke":        {"tr": "felç (inme) belirtisi",   "en": "stroke symptoms"},
    "bleeding":      {"tr": "ağır kanama",             "en": "severe bleeding"},
}


def flag_names(categories, lang: str) -> str:
    return ", ".join(RED_FLAG_LABELS[c][lang] for c in categories)
