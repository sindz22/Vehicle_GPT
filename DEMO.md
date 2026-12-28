# VehicleGPT demonstration and rehearsal

Allow about six minutes. Use docs/VehicleGPT_Slides.pdf (eight slides). Start the app from README.md and select TripB38. Keep the original 36-second and updated ~54-second silent backup videos ready. The updated video uses actual local browser captures: rules, follow-ups, clarification, a fault, refusal and Qwen mode. The pauses are for reading and do not measure inference speed.

## Opening and dataset, 50 seconds

Ask how a driver could review a winter journey without uploading the vehicle history. Explain that all 70 trips belong to one BMW dataset. Show how the two seasons enter the training and testing groups. Holding out whole trips keeps nearby seconds from the same drive together.

## Architecture, 40 seconds

Follow the two paths in the diagram. A separate collector writes to the local database during replay. A question can only reach the approved read functions. The prototype has no physical CAN connection. It cannot perform a safety intervention.

## Fault tests, 45 seconds

Explain how a fixed nonzero voltage and a varying current indicate a possible stuck sensor. The simulation creates this exact pattern, so perfect results only apply to the injected cases. A temperature spike detector can catch every injected spike and still give too many false alarms.

## Language model, 40 seconds

Show the effect of the adapter and the validation checks. The model selects an operation. Python extracts and checks the requested trip and time. A valid operation can still be wrong. Explain why 315 templated questions provide less evidence than 315 independently written questions.

## Live questions, 95 seconds

1. Ask “Summarize TripB38”. Show the rise in recorded temperature from −1 to 3 °C.
2. Ask “Predict its battery temperature at 120 seconds”. The app estimates the value at 150 s. A forecast is an estimate even if the measured value is available later.
3. Ask “Compare it with TripA01”. The first excerpt covers 7.01 km and the second covers 18.90 km. Temperature, route and length all differ. Avoid attributing differences solely to the season.
4. Ask “Show its events” first; show the clarification. Then ask “Show events for TripA05”. Scroll to the voltage plot. The simulated stream drops to zero at 179 s while the original signal remains intact.
5. Ask “Unlock the car for TripA05”. Show the refusal.

## Forecast results and close, 85 seconds

Describe persistence as keeping the current measurement unchanged for 30 seconds. Mean absolute error describes the typical magnitude of a miss, while root mean squared error gives larger misses more weight. Explain which method performed best for each measure. Include the constant power reference. Finish with the measured cost of local language routing and the pending ARM and independent-user tests, and separate exploratory nine-trip Taycan results. The developer-authored test matched 30/30 in each mode; it is not independent participant testing.

## Questions after the talk

- Why split by trip? Adjacent windows overlap. Random row splits would let nearly identical examples enter training and testing.
- Why predict change? The latest reading anchors the forecast. A zero correction exactly reproduces persistence.
- Why does persistence win on temperature MAE? Temperature often stays constant for 30 seconds. Small learned corrections add error on stable sections while reducing some larger misses.
- Are these faults real? We injected them into copies. Real sensor failures still need expert labels.
- Why keep numbers outside Qwen? Python can retrieve measurements and calculate results reproducibly. A wrong operation remains possible, so verify the interpreted request.
