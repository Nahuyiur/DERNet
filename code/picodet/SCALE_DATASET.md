# picodet — scale × dataset alignment

Common datasets: `visdrone`, `uavdt`, `tinyperson`, `dotav1`
Common scales: `small`, `large`

| Scale | Dataset | Native config / entry |
|-------|---------|------------------------|
| small | visdrone | `improved/configs/.tmp/picodet_m_416_visdrone.yml` |
| small | uavdt | `baseline/configs/.tmp/picodet_m_416_uavdt.yml` |
| small | tinyperson | `improved/configs/.tmp/picodet_m_416_tinyperson.yml` |
| small | dotav1 | `improved/configs/.tmp/picodet_m_416_dotav1.yml` |
| large | visdrone | `improved/configs/.tmp/picodet_l_640_visdrone.yml` |
| large | uavdt | `improved/configs/.tmp/picodet_l_640_uavdt.yml` |
| large | tinyperson | `improved/configs/.tmp/picodet_l_640_tinyperson.yml` |
| large | dotav1 | `improved/configs/.tmp/picodet_l_640_dotav1.yml` |

## Notes
- `small` = `picodet_m_416`; `large` = `picodet_l_640`.
- Code variants: `baseline/` (vanilla) and `improved/` (freq-enhanced).

## Unified paths
- Data: `../dataset/<dataset>/` (shared at `code/dataset/`)
- Weights: `weights/<scale>/<dataset>/`
