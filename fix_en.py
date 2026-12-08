import re
p = "predictor/templates/predictor/dashboard.html"
t = open(p, encoding="utf-8").read()
t = re.sub(r"\s*\((Khali Jagah Par Ghar|Sirf Khali Zameen|Bana Hua Ghar)\)", "", t)
open(p, "w", encoding="utf-8").write(t)
print("Done! Hindi text removed:", "Khali Jagah" not in t)
