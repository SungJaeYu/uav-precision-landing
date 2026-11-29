# UAV Precision Landing

Vision-guided UAV landing with a C++ companion application, PX4 simulation, and reproducible perception and latency evaluation.

카메라로 지정 착륙 패드를 관측하고 상대 위치를 추정해 접근·정렬·하강을 판단하는 프로젝트입니다. 관측이 오래되거나 인식이 끊기면 하강을 보류·중단하도록 설계하고, 인식 품질과 처리 지연이 착륙 결과에 미치는 영향을 비교합니다.
