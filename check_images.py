import os
from PIL import Image

IMAGE_DIR = "Dataset/train.images"

extensions = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]

total = 0
good = 0
bad = 0

print("=" * 50)
print("CHECKING ALL IMAGES")
print("=" * 50)

for filename in os.listdir(IMAGE_DIR):

    if not any(filename.endswith(ext) for ext in extensions):
        continue

    total += 1

    path = os.path.join(IMAGE_DIR, filename)

    try:
        with Image.open(path) as img:
            img.verify()

        # Open again after verify
        with Image.open(path) as img:
            img.load()

        good += 1

    except Exception as e:
        bad += 1

        print("\n❌ BROKEN IMAGE:")
        print(filename)
        print("Error:", e)

print("\n" + "=" * 50)
print("RESULT")
print("=" * 50)

print("Total images :", total)
print("Good images  :", good)
print("Broken images:", bad)

if bad == 0:
    print("\n✅ All images are valid!")
else:
    print("\n⚠️ Broken images found. Do not delete them yet.")