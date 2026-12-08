# Downloads some Tamil text from AI4Bharat's Sangraha dataset into tamil.txt
#   pip install datasets
#   python get_tamil_data.py

from datasets import load_dataset

NUM_DOCUMENTS = 20000   # start small (~50-100 MB). Increase later for a better model.

# streaming=True means we read it piece by piece, without downloading everything
ds = load_dataset("ai4bharat/sangraha", data_dir="verified/tam",
                  split="train", streaming=True)

with open("tamil.txt", "w", encoding="utf-8") as f:
    for i, row in enumerate(ds):
        if i >= NUM_DOCUMENTS:
            break
        f.write(row["text"].strip() + "\n\n")
        if i % 1000 == 0:
            print(f"{i} documents saved...")

print("Done! Tamil text saved to tamil.txt")