# Fingerprint Gen V1 (Public Release)

This public release contains the minimum code required to reproduce the core pipeline, without any datasets or sensitive outputs.

## Contents
- Core scripts: `attn_blocks.py`, `attn_blocks_sd15.py`, `multi_ip_adapter_with_control_padding_rw.py`, `batch_multi_ip_adapter_control_padding_rw.py`
- IP-Adapter module: `ip_adapter/`
- Tools: `tools/`
- Environment file: `environment_is.yml`

## Environment Setup
```bash
conda env create -f code/environment_is.yml
conda activate instantstyle2
```

## Data
This release does **not** include any datasets. Please obtain the required data through the proper licenses and place it according to your internal workflow.

## Usage
Run the main pipeline scripts in the `code/` directory. Refer to your internal experiment scripts or paper for exact parameters.

## License & Third-Party
Do not redistribute third-party data or weights unless their licenses explicitly अनुमति it. Provide download links and checksums instead.

## Contact
For questions, please contact the authors.