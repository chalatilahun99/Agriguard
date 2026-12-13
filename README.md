# Agriguard
AgriGuard is a Python prototype that turns crop field observations into clear actions. It tracks coffee, maize, teff, wheat and sorghum, flags possible outbreaks, estimates irrigation needs, ranks problems by urgency and creates charts and reports. Tested with sample data; next steps are real field testing and local languages.
## Results

![AgriGuard dashboard](agriguard_diagnostic_dashboard.png)

## Features

- Flags unusual jumps in severity for each plot
- Estimates soil moisture and irrigation needs
- Ranks problems by urgency and suggests actions
- Saves a chart, a CSV file and a JSON report

## How to run

```
pip install numpy pandas matplotlib
python agriguard.py
```

## Limitations

- Tested with sample data, not real field measurements
- Calculations are rough estimates that have not been validated
- Leaf images are not classified yet

## Next steps

Real field testing, a leaf disease image model, and advice in Afaan Oromo and Amharic.

## Author

Chala Tilahun Kebaba, Addis Ababa, Ethiopia.

An AI assistant helped with debugging, 
