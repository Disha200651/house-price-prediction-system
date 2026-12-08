p = "predictor/templates/predictor/dashboard.html"
t = open(p, encoding="utf-8").read()

# 1. Add id="modeSelect" and onchange="togglePropertyFields()" to property_mode dropdown
t = t.replace(
    '<select name="property_mode" class="form-select border-primary">',
    '<select name="property_mode" id="modeSelect" class="form-select border-primary" onchange="togglePropertyFields()">'
)

# 2. Wrap Age, Bedrooms, Bathrooms, Garage, and Quality inside id="houseOnlyFields"
t = t.replace(
    '<div class="col-6">\n                            <label class="form-label fw-semibold small">Building Age (0 = New)</label>',
    '<div class="col-6" id="ageFieldBox">\n                            <label class="form-label fw-semibold small">Building Age (0 = New)</label>'
)
t = t.replace(
    '<div class="row g-3 mb-3">\n                        <div class="col-4">\n                            <label class="form-label fw-semibold small">Bedrooms</label>',
    '<div id="houseOnlyFields">\n                    <div class="row g-3 mb-3">\n                        <div class="col-4">\n                            <label class="form-label fw-semibold small">Bedrooms</label>'
)
t = t.replace(
    '<div class="col-6">\n                            <label class="form-label fw-semibold small">Construction Quality</label>',
    '<div class="col-6" id="qualityFieldBox">\n                            <label class="form-label fw-semibold small">Construction Quality</label>'
)
t = t.replace(
    '<button type="submit" class="btn btn-primary w-100 fw-semibold py-2">',
    '</div>\n                    <button type="submit" class="btn btn-primary w-100 fw-semibold py-2">'
)

# 3. Add JavaScript to hide house fields when "Vacant Plot Only" is chosen
js_addon = '''
function togglePropertyFields() {
    const mode = document.getElementById("modeSelect").value;
    const isVacant = (mode === "Vacant Plot Only");
    document.getElementById("houseOnlyFields").style.display = isVacant ? "none" : "block";
    document.getElementById("ageFieldBox").style.display = (mode === "Ready House Valuation") ? "block" : "none";
}
window.addEventListener("DOMContentLoaded", togglePropertyFields);
</script>'''

t = t.replace('</script>', js_addon)
open(p, "w", encoding="utf-8").write(t)
print("Dynamic Vacant Plot UI updated!")
