# Data

Place the training file here as `train.csv`. It is not included in this repository, and
everything else in this folder is ignored by git.

| Column | Type | Notes |
|---|---|---|
| `flight` | text | Flight number, e.g. `6E 285` |
| `airline` | text | May be missing (about 20%) |
| `source_city`, `destination_city` | text | Fictional city names |
| `departure_time`, `arrival_time` | text | `Early_Morning`, `Morning`, `Afternoon`, `Evening`, `Night`, `Late_Night` |
| `stops` | text | `zero`, `one`, `two_or_more` |
| `flight_class` | text | `Economy`, `Business` |
| `duration` | number | Hours; may be missing (about 20%) |
| `days_left` | integer | Days between booking and departure |
| `price` | number | Target |

Extra columns such as `id` are ignored.
