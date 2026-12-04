"""Build data/catalog.json - a *representative sample* catalog for SouqSmart.

IMPORTANT: Prices are illustrative sample values in EGP (roughly the Egyptian market range),
NOT live scraped prices. Store offsets and sample reviews are generated deterministically.
Swap this file for a real scraper/CSV import without changing anything downstream: the rest of
the system only reads data/catalog.json.
"""
import json
import random
from datetime import date
from pathlib import Path

TODAY = date.today().isoformat()
STORES = ["Amazon.eg", "Noon", "Jumia"]

# brand, name, price, chipset, tier(1-5), ram, storage, battery_mah, camera_mp, refresh_hz, rating
PHONES = [
    ("Samsung", "Galaxy A06", 4600, "Helio G85", 1, 4, 64, 5000, 50, 60, 4.0),
    ("Samsung", "Galaxy A16", 7200, "Helio G99", 2, 6, 128, 5000, 50, 90, 4.2),
    ("Samsung", "Galaxy A26 5G", 11500, "Exynos 1380", 3, 8, 256, 5000, 50, 120, 4.3),
    ("Samsung", "Galaxy A56 5G", 19500, "Exynos 1580", 4, 8, 256, 5000, 50, 120, 4.5),
    ("Samsung", "Galaxy S24 FE", 28500, "Exynos 2400e", 5, 8, 256, 4700, 50, 120, 4.6),
    ("Xiaomi", "Redmi 14C", 5100, "Helio G81 Ultra", 1, 4, 128, 5160, 50, 90, 4.1),
    ("Xiaomi", "Redmi Note 14", 10800, "Helio G99 Ultra", 2, 8, 256, 5500, 108, 120, 4.4),
    ("Xiaomi", "Redmi Note 14 Pro 5G", 15500, "Dimensity 7300 Ultra", 3, 8, 256, 5110, 200, 120, 4.5),
    ("Xiaomi", "Poco X7 Pro", 18900, "Dimensity 8400 Ultra", 5, 12, 256, 6000, 50, 120, 4.6),
    ("Xiaomi", "Xiaomi 14T", 26500, "Dimensity 8300 Ultra", 4, 12, 256, 5000, 50, 144, 4.5),
    ("Oppo", "A58", 7800, "Helio G85", 1, 6, 128, 5000, 50, 90, 4.0),
    ("Oppo", "Reno 12F 5G", 14800, "Dimensity 6300", 2, 8, 256, 5000, 50, 120, 4.2),
    ("Realme", "C61", 6000, "Unisoc T612", 1, 6, 128, 5000, 50, 90, 4.0),
    ("Realme", "13 Pro 5G", 16900, "Snapdragon 7s Gen 2", 3, 8, 256, 5200, 50, 120, 4.4),
    ("Infinix", "Hot 50", 6900, "Helio G81 Ultra", 1, 8, 256, 5000, 50, 120, 4.1),
    ("Infinix", "Note 40 Pro", 9900, "Helio G99", 2, 8, 256, 5000, 108, 120, 4.2),
    ("Honor", "X8b", 9400, "Snapdragon 680", 1, 8, 256, 4500, 108, 90, 4.1),
    ("Apple", "iPhone 15", 38500, "A16 Bionic", 5, 6, 128, 3349, 48, 60, 4.7),
]
FIVE_G = {"Poco X7 Pro", "Xiaomi 14T", "Galaxy S24 FE", "iPhone 15", "13 Pro 5G"}

# brand, name, price, cpu, cpu_tier, ram, ssd, gpu, gpu_tier, screen, oled, battery_wh, weight_kg, rating
LAPTOPS = [
    ("Lenovo", "IdeaPad Slim 3 15 (i3)", 19500, "Core i3-1315U", 2, 8, 256, "Intel UHD", 0, '15.6" FHD', False, 47, 1.62, 4.0),
    ("Lenovo", "IdeaPad Slim 3 15 (i5)", 27500, "Core i5-13420H", 4, 16, 512, "Intel UHD", 0, '15.6" FHD', False, 50, 1.62, 4.3),
    ("Lenovo", "LOQ 15 RTX 3050", 36500, "Core i5-12450HX", 4, 16, 512, "RTX 3050 6GB", 2, '15.6" FHD 144Hz', False, 60, 2.40, 4.4),
    ("Lenovo", "ThinkPad E14 Gen 5", 33000, "Core i5-1335U", 3, 16, 512, "Intel Iris Xe", 0, '14" FHD', False, 57, 1.41, 4.4),
    ("HP", "15-fd (i3)", 20500, "Core i3-1315U", 2, 8, 512, "Intel UHD", 0, '15.6" FHD', False, 41, 1.59, 4.0),
    ("HP", "15-fd (i5)", 28500, "Core i5-1335U", 3, 16, 512, "Intel Iris Xe", 0, '15.6" FHD', False, 41, 1.59, 4.2),
    ("HP", "Victus 15 RTX 2050", 35000, "Ryzen 5 7535HS", 4, 16, 512, "RTX 2050 4GB", 2, '15.6" FHD 144Hz', False, 70, 2.29, 4.2),
    ("HP", "Pavilion 14", 34000, "Ryzen 7 7730U", 4, 16, 512, "AMD Radeon", 0, '14" 2.2K', False, 43, 1.41, 4.3),
    ("Dell", "Inspiron 15 3520", 25000, "Core i5-1235U", 3, 8, 512, "Intel Iris Xe", 0, '15.6" FHD 120Hz', False, 41, 1.65, 4.0),
    ("Dell", "Inspiron 15 3530", 38500, "Core i7-1355U", 4, 16, 512, "Intel Iris Xe", 0, '15.6" FHD 120Hz', False, 54, 1.65, 4.2),
    ("Dell", "G15 5530 RTX 4050", 62000, "Core i7-13650HX", 5, 16, 512, "RTX 4050 6GB", 3, '15.6" FHD 165Hz', False, 86, 2.66, 4.5),
    ("Asus", "Vivobook Go 15", 17900, "Ryzen 3 7320U", 1, 8, 256, "AMD Radeon", 0, '15.6" FHD', False, 42, 1.63, 3.9),
    ("Asus", "Vivobook 15 (i5)", 26500, "Core i5-1235U", 3, 16, 512, "Intel Iris Xe", 0, '15.6" FHD', False, 42, 1.70, 4.2),
    ("Asus", "TUF Gaming F15 RTX 3050", 40500, "Core i5-12500H", 4, 16, 512, "RTX 3050 4GB", 2, '15.6" FHD 144Hz', False, 48, 2.20, 4.4),
    ("Asus", "Zenbook 14 OLED", 48000, "Core Ultra 5 125H", 5, 16, 512, "Intel Arc", 1, '14" 2.8K OLED', True, 75, 1.28, 4.6),
    ("Acer", "Aspire 3 (Ryzen 5)", 21000, "Ryzen 5 7520U", 3, 8, 512, "AMD Radeon", 0, '15.6" FHD', False, 50, 1.70, 4.0),
    ("Acer", "Nitro V 15 RTX 4050", 50500, "Core i5-13420H", 4, 16, 512, "RTX 4050 6GB", 3, '15.6" FHD 144Hz', False, 57, 2.10, 4.5),
    ("Apple", "MacBook Air M2", 54000, "Apple M2", 5, 8, 256, "Apple 8-core GPU", 1, '13.6" Liquid Retina', False, 52, 1.24, 4.8),
]

# brand, name, price, type, anc, battery_h, driver_mm, bt, audio_tier(1-5), multipoint, rating
HEADPHONES = [
    ("Anker Soundcore", "Q20i", 2300, "over-ear", True, 40, 40, 5.3, 3, True, 4.3),
    ("Anker Soundcore", "Life Q30", 3600, "over-ear", True, 40, 40, 5.0, 4, True, 4.5),
    ("Anker Soundcore", "P30i", 1900, "earbuds", True, 45, 11, 5.3, 3, True, 4.1),
    ("Anker Soundcore", "R50i", 900, "earbuds", False, 30, 10, 5.3, 2, False, 4.0),
    ("JBL", "Tune 520BT", 1800, "on-ear", False, 57, 32, 5.3, 2, False, 4.2),
    ("JBL", "Tune 770NC", 3700, "over-ear", True, 70, 40, 5.3, 3, True, 4.4),
    ("JBL", "Wave Beam", 2100, "earbuds", False, 32, 8, 5.2, 3, False, 4.1),
    ("JBL", "Live 670NC", 5200, "on-ear", True, 65, 40, 5.3, 4, True, 4.4),
    ("Sony", "WH-CH520", 2600, "on-ear", False, 50, 30, 5.2, 3, True, 4.3),
    ("Sony", "WH-1000XM5", 15500, "over-ear", True, 30, 30, 5.2, 5, True, 4.8),
    ("Sony", "WF-C510", 2900, "earbuds", False, 22, 6, 5.3, 3, False, 4.1),
    ("Samsung", "Galaxy Buds FE", 3800, "earbuds", True, 30, 12, 5.4, 3, False, 4.2),
    ("Samsung", "Galaxy Buds3 Pro", 11500, "earbuds", True, 30, 11, 5.4, 5, True, 4.6),
    ("Apple", "AirPods 4 (ANC)", 11000, "earbuds", True, 30, 11, 5.3, 4, True, 4.6),
    ("Apple", "AirPods Pro 2", 14500, "earbuds", True, 30, 11, 5.3, 5, True, 4.8),
    ("Xiaomi", "Redmi Buds 6 Active", 750, "earbuds", False, 30, 6, 5.4, 2, False, 3.9),
    ("Xiaomi", "Redmi Buds 6 Pro", 2400, "earbuds", True, 36, 12, 5.3, 3, True, 4.2),
    ("Realme", "Buds T300", 1500, "earbuds", True, 40, 12, 5.3, 3, False, 4.2),
]

# One product is deliberately out of stock everywhere -> exercises the "unavailable" price path.
OUT_OF_STOCK_EVERYWHERE = {"Galaxy Buds3 Pro"}


def offers_for(pid: str, price: int, name: str):
    rng = random.Random(pid)
    stores = STORES[:]
    rng.shuffle(stores)
    n = rng.choice([2, 3, 3, 3])  # not every store lists every product
    offers = []
    for s in sorted(stores[:n]):
        factor = 1 + rng.randint(-3, 4) / 100
        offers.append({
            "store": s,
            "price_egp": int(round(price * factor / 50.0) * 50),
            "in_stock": name not in OUT_OF_STOCK_EVERYWHERE and rng.random() > 0.08,
            "url": f"https://{s.lower().replace('.', '-')}.example/{pid.lower()}",
            "last_checked": TODAY,
        })
    return offers


def reviews_for(pid, cat, specs, rating):
    rng = random.Random("r" + pid)
    pos, neg = [], []
    if cat == "phone":
        if specs["battery_mah"] >= 5000:
            pos.append(("Battery easily lasts a full day and a half.", "البطارية بتكمل معايا يوم ونص مستريح."))
        if specs["refresh_hz"] >= 120:
            pos.append((f"Very smooth {specs['refresh_hz']}Hz screen.", f"الشاشة سلسة جداً بتردد {specs['refresh_hz']} هرتز."))
        if specs["camera_mp"] >= 100:
            pos.append(("Sharp photos in good daylight.", "الكاميرا ممتازة في الإضاءة الجيدة."))
        if specs["benchmark_tier"] >= 4:
            pos.append(("Runs heavy games with no lag.", "بيشغل الألعاب التقيلة من غير تقطيع."))
        if specs["benchmark_tier"] <= 2:
            neg.append(("Gets slow when many apps are open.", "بيبطّأ شوية لما أفتح تطبيقات كتير."))
        if specs["storage_gb"] <= 128:
            neg.append(("Storage fills up quickly.", "المساحة بتمتلي بسرعة."))
        if specs["battery_mah"] < 4800:
            neg.append(("Battery is only average with heavy use.", "البطارية عادية مع الاستخدام الكتير."))
    elif cat == "laptop":
        if specs["benchmark_tier"] >= 4:
            pos.append(("Fast for multitasking and work.", "سريع جداً في الشغل وفتح برامج كتير."))
        if specs["gpu_tier"] >= 2:
            pos.append(("Plays modern games at good settings.", "بيشغل الألعاب الحديثة بإعدادات حلوة."))
        if specs["oled"]:
            pos.append(("The OLED screen colors are stunning.", "شاشة الـ OLED ألوانها خرافية."))
        if specs["weight_kg"] <= 1.45:
            pos.append(("Light enough to carry all day.", "خفيف وسهل تشيله طول اليوم."))
        if specs["ram_gb"] <= 8:
            neg.append(("8GB RAM feels tight with many tabs open.", "رامات 8 جيجا ضعيفة مع تابات كتير."))
        if specs["gpu_tier"] >= 2:
            neg.append(("Heavy and the battery drains fast when gaming.", "تقيل والبطارية بتخلص بسرعة في الجيمنج."))
        if specs["battery_wh"] < 45:
            neg.append(("Battery lasts only a few hours.", "البطارية بتقعد كام ساعة بس."))
    else:
        if specs["anc"]:
            pos.append(("Noise cancelling works well on the metro and commute.", "عزل الضوضاء ممتاز في المواصلات."))
        if specs["battery_hours"] >= 40:
            pos.append(("Battery lasts for days, rarely need to charge.", "البطارية بتقعد أيام من غير شحن."))
        if specs["audio_tier"] >= 4:
            pos.append(("Sound is rich and detailed.", "جودة الصوت عالية وتفاصيله واضحة."))
        if not specs["anc"]:
            neg.append(("No noise cancelling, outside noise gets in.", "مفيش عزل ضوضاء، الصوت الخارجي بيدخل."))
        if specs["audio_tier"] <= 2:
            neg.append(("Bass is okay but the sound is basic.", "الصوت عادي مقارنة بالسعر."))
        if specs["type"] == "earbuds":
            neg.append(("Fit can feel loose during workouts.", "مش ثابتة أوي وانا بتمرن."))
    value = [("Good value for the price in Egypt.", "سعره حلو بالنسبة للمواصفات."),
             ("Worth it compared to similar options.", "يستاهل مقارنة بالمنافسين.")]
    pos.append(rng.choice(value))
    if not neg:
        neg.append(("Nothing major, just wish it were a bit cheaper.", "مفيش عيوب كبيرة، بس كنت أتمنى سعره أقل شوية."))
    chosen = [(rng.choice(pos), True), (rng.choice(pos), True), (rng.choice(neg), False)]
    if chosen[0][0] == chosen[1][0]:
        chosen[1] = (rng.choice(value), True)
    out = []
    for i, ((en, ar), good) in enumerate(chosen):
        out.append({
            "text": ar if i % 2 else en,
            "lang": "ar" if i % 2 else "en",
            "rating": int(round(min(5, rating + 0.4))) if good else max(2, int(round(rating - 1.3))),
            "store": STORES[(i + len(pid)) % 3],
        })
    return out


def main():
    catalog = []
    for i, p in enumerate(PHONES, 1):
        brand, name, price, chip, tier, ram, sto, bat, cam, hz, rt = p
        specs = dict(chipset=chip, benchmark_tier=tier, ram_gb=ram, storage_gb=sto, battery_mah=bat,
                     camera_mp=cam, refresh_hz=hz, network="5G" if ("5G" in name or name in FIVE_G) else "4G")
        tags = []
        if specs["network"] == "5G": tags.append("5g")
        if bat >= 5000: tags.append("long_battery")
        if cam >= 108 or tier >= 5: tags.append("good_camera")
        if tier >= 4: tags.append("gaming")
        if brand == "Apple": tags.append("ios")
        desc = (f"{brand} {name} is a {specs['network']} smartphone with {chip}, {ram}GB RAM and {sto}GB storage. "
                f"It has a {bat}mAh battery, a {cam}MP main camera and a {hz}Hz display.")
        catalog.append(("PH-%03d" % i, "phone", brand, name, price, specs, tags, desc, rt))
    for i, p in enumerate(LAPTOPS, 1):
        brand, name, price, cpu, tier, ram, ssd, gpu, gt, scr, oled, wh, kg, rt = p
        specs = dict(cpu=cpu, benchmark_tier=tier, ram_gb=ram, storage_gb=ssd, gpu=gpu, gpu_tier=gt,
                     screen=scr, oled=oled, battery_wh=wh, weight_kg=kg)
        tags = []
        if gt >= 2: tags.append("gaming")
        if oled: tags.append("oled")
        if kg <= 1.45: tags.append("light")
        if wh >= 60: tags.append("long_battery")
        if ram >= 16: tags.append("multitasking")
        if brand == "Apple": tags.append("ios")
        desc = (f"{brand} {name} laptop with {cpu}, {ram}GB RAM, {ssd}GB SSD and {gpu} graphics. "
                f"{scr} display, {kg}kg, {wh}Wh battery.")
        catalog.append(("LP-%03d" % i, "laptop", brand, name, price, specs, tags, desc, rt))
    for i, p in enumerate(HEADPHONES, 1):
        brand, name, price, typ, anc, bh, drv, bt, at, mp, rt = p
        specs = dict(type=typ, anc=anc, battery_hours=bh, driver_mm=drv, bluetooth=bt, audio_tier=at, multipoint=mp)
        tags = ["wireless"]
        if anc: tags.append("anc")
        if bh >= 40: tags.append("long_battery")
        if mp: tags.append("multipoint")
        if typ == "earbuds": tags.append("earbuds")
        if brand == "Apple": tags.append("ios")
        desc = (f"{brand} {name} wireless {typ} headphones, Bluetooth {bt}, {bh} hours battery, {drv}mm drivers"
                f"{', with active noise cancelling' if anc else ''}.")
        catalog.append(("HP-%03d" % i, "headphones", brand, name, price, specs, tags, desc, rt))

    items = []
    for pid, cat, brand, name, price, specs, tags, desc, rt in catalog:
        items.append({
            "id": pid, "name": f"{brand} {name}", "brand": brand, "category": cat,
            "specs": specs, "tags": tags, "description": desc,
            "offers": offers_for(pid, price, name),
            "rating": rt, "reviews": reviews_for(pid, cat, specs, rt),
            "last_updated": TODAY,
        })
    out = Path(__file__).resolve().parent.parent / "data" / "catalog.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {len(items)} products -> {out}")


if __name__ == "__main__":
    main()
