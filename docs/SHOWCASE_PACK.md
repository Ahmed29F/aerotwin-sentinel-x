# AeroTwin-Sentinel X — Showcase, Portfolio & Admissions Pack

Links:
- Source Repository: `https://github.com/Ahmed29F/aerotwin-sentinel-x`
- Live 3D Static Replay Workbench: `https://ahmed29f.github.io/aerotwin-sentinel-x/`

---

## 1. Portfolio Integration Copy (`ahmed-smail.me`)

### Project Card Summary
**AeroTwin-Sentinel X — Physics-Informed UAV Digital Twin & Cyber-Resilience Workbench**
Built a zero-cloud, deterministic 6-DoF quadrotor simulation and anomaly-response platform in Python (`400 Hz` RK4 dynamics) paired with a `Three.js` 3D telemetry bench. By running a GPS-isolated 6-DoF physics twin alongside a 9-state Extended Kalman Filter (`EKF`), the system catches slow-ramp GPS spoofing that single-step innovation checks miss, quarantines compromised channels, and executes autonomous Return-to-Home (`RTH`).

### 4-Stage Interactive Architecture Pipeline
1. **Stage 01 — 6-DoF RK4 & Cascaded GNC (`400 Hz`):** Classical 4th-order Runge-Kutta rigid-body dynamics in `NED/FRD` coordinates driven by an invertible X-frame mixer and outer-position / inner-attitude PID loops.
2. **Stage 02 — Multi-Rate Stochastic Sensors (`200 / 50 / 10 Hz`):** Asynchronous MEMS IMU, barometer, magnetometer, and `50 ms`-delayed GPS streams with $\sqrt{\Delta t}$-scaled random-walk bias drift and `SeedSequence` isolation.
3. **Stage 03 — Dual-Model EKF Digital Twin:** A 9-state EKF tracks position, velocity, attitude, and $3\sigma$ covariance while a parallel GPS-free 6-DoF twin exposes gradual velocity-matched ramp spoofing.
4. **Stage 04 — Hybrid ML Quarantine & Safe RTH:** A 9-feature `IsolationForest` + chi-square detector attributes faults by sensor channel (`gps`, `imu`, `actuator`), isolates corrupted feeds, and hands control to twin-anchored RTH recovery.

### Verified Metrics Highlights (Seed 42, 18.0 s Window)
- **Nominal Patrol:** `0.000` false-positive rate, `0.28 m` EKF position RMSE.
- **Stealth GPS Drift (`0.9, 0.6 m/s` ramp):** Detection `F1 = 0.871` (`2750 ms`); autonomous quarantine drops position RMSE from `6.14 m` to `0.77 m` and max deviation from `12.79 m` to `3.23 m`.
- **GPS Replay / Freeze:** Detected in `50 ms` (`F1 = 0.998`); prevents catastrophic divergence (`664.93 m` max deviation reduced to `2.28 m`).
- **Actuator Degradation (`-35%` Rotor 0 thrust):** Detected in `400 ms` (`F1 = 0.955`) with `0.28 m` RMSE.
- **Observed Limitation (IMU Bias Injection):** Detected in `125 ms` (`F1 = 0.995`), lowering RMSE from `1.39 m` to `1.23 m`, though pre-quarantine attitude transients still breach the `30 m` horizontal geofence without optical-flow aiding.

### Drop-in Portfolio Embed Snippet (`ahmed-smail.me`)
```html
<section id="aerotwin-sentinel-x" class="project-showcase">
  <div class="project-header">
    <h3>AeroTwin-Sentinel X — Physics-Informed UAV Digital Twin</h3>
    <div class="project-links">
      <a href="https://ahmed29f.github.io/aerotwin-sentinel-x/" target="_blank" rel="noopener">Live 3D Replay</a>
      <a href="https://github.com/Ahmed29F/aerotwin-sentinel-x" target="_blank" rel="noopener">Source Code</a>
    </div>
  </div>
  <p>
    Deterministic 400 Hz 6-DoF quadrotor simulator, dual-model EKF Digital Twin, and hybrid
    IsolationForest anomaly quarantine bench running in browser replay mode with zero backend cost.
  </p>
  <iframe
    src="https://ahmed29f.github.io/aerotwin-sentinel-x/"
    title="AeroTwin-Sentinel X 3D Digital Twin Workbench"
    loading="lazy"
    style="width: 100%; height: 640px; border: 1px solid #252d3a; border-radius: 6px; background: #0e1116;"
  ></iframe>
</section>
```

---

## 2. English LinkedIn Launch Post

A slow `0.9 m/s` GPS spoofing ramp breaks naive Kalman filters quietly. Because each 10 Hz fix shifts by less than normal GNSS noise, the filter absorbs the bias into its velocity estimate and steers the aircraft off course without tripping single-step innovation alarms.

I built AeroTwin-Sentinel X to test that exact failure mode on a standard laptop at zero operational cost.

Inside a deterministic 400 Hz 6-DoF quadrotor simulator (`NED/FRD` frames, RK4 integration, multi-rate delayed sensors), a 9-state Extended Kalman Filter runs alongside a GPS-isolated physics twin driven only by commanded rotor speeds. When an `IsolationForest` and chi-square residual detector catches divergence, the safety engine isolates the compromised sensor and triggers Return-to-Home (`RTH`).

Numbers from the automated 10-run ablation benchmark (`seed=42`, `18 s` flights):
- Nominal patrol: `0.000` false-positive rate, `0.28 m` position RMSE.
- Stealth GPS drift: position RMSE dropped from `6.14 m` to `0.77 m` (`F1 = 0.871`).
- GPS replay/freeze: detected in `50 ms`, cutting max deviation from `664.93 m` to `2.28 m` (`F1 = 0.998`).
- Actuator degradation (-35% Rotor 0): detected in `400 ms` (`F1 = 0.955`).

And where did it still fall short? Injecting persistent IMU accel/gyro bias was caught in `125 ms` (`F1 = 0.995`), yet the initial attitude kick before quarantine still pushed the airframe past the 30 m geofence without optical-flow aiding. Documenting that limit matters as much as the wins.

You can test the 3D Digital Twin directly in your browser (static flight-recorder replay, zero backend) or run the live 20 Hz FastAPI/WebSocket server locally.

Live 3D Demo: https://ahmed29f.github.io/aerotwin-sentinel-x/
GitHub: https://github.com/Ahmed29F/aerotwin-sentinel-x

#CyberPhysicalSystems #DigitalTwin #AutonomousSystems #AerospaceEngineering #MachineLearning #Python #CyberSecurity

---

## 3. Arabic LinkedIn Launch Post (صياغة بشرية مباشرة)

أخطر هجمات الـ GPS على الطائرات المسيرة ما هي القفزات المفاجئة، بل الانحراف البطيء التدريجي (Stealth Drift). لو زوّرت الإشارة بمعدل أقل من متر في الثانية، مرشح كالمان التقليدي يمتص الخطأ تدريجياً داخل تقدير السرعة ويحرف الدرون عن مساره بصمت بدون ما يرن أي إنذار لحظي.

عشان أختبر هذه الثغرة وأعالجها عملياً بتكلفة تشغيلية صفر، بنيت منصة **AeroTwin-Sentinel X**.

الفكرة تعتمد على تشغيل **توأمين متوازيين** داخل محاكي فيزيائي `6-DoF` بسرعة `400 Hz` على جهاز عادي:
1. مرشح كالمان (`9-State EKF`) يدمج الحساسات متعددة الترددات (`IMU`, `Baro`, `GPS` متأخر).
2. توأم فيزيائي موازٍ معزول تماماً عن إشارة الـ GPS يعتمد فقط على معادلات الدفع والأمر الحركي للمراوح.

مجرد ما يتعارض التوأمان أو يكشف نموذج (`IsolationForest` + اختبارات $\chi^2$) شذوذاً في البواقي، يعزل محرك السلامة القناة المخترقة فوراً ويفعّل العودة الآمنة (`RTH`).

النتائج الفعلية من اختبارات الـ Ablation (`seed=42`):
- **الطيران الطبيعي:** نسبة إنذارات كاذبة `0.000` وخطأ موقع `0.28 m`.
- **تضليل GPS التدريجي:** خفّض العزل التلقائي متوسط خطأ الموقع من `6.14 m` إلى `0.77 m`، وأقصى انحراف من `12.79 m` إلى `3.23 m`.
- **تجميد وإعادة بث GPS:** كشف خلال `50 ms` (`F1 = 0.998`) ومنع انحرافاً كارثياً من `664.93 m` إلى `2.28 m`.
- **عطل جزئي في مروحة (-35%):** كشف خلال `400 ms` (`F1 = 0.955`).

وبكل شفافية هندسية: في سيناريو حقن انحياز الـ `IMU`، كشف النظام الهجوم خلال `125 ms`، لكن الصدمة الأولية للزاوية قبل العزل ما زالت تتجاوز السياج الجغرافي (`30 m`) بدون حساس بصري مساعد (`Optical Flow`)—وهذه النقطة مسجلة بوضوح في قسم حدود النظام.

تقدر تفتح واجهة الـ 3D التفاعلية وتجرب السيناريوهات من المتصفح مباشرة، أو تشغل السيرفر الحي محلياً:
العرض التفاعلي 3D: https://ahmed29f.github.io/aerotwin-sentinel-x/
المستودع البرمجي: https://github.com/Ahmed29F/aerotwin-sentinel-x

#الأمن_السيبراني #التوأم_الرقمي #الذكاء_الاصطناعي #تعلم_الآلة #الدرون #هندسة_البرمجيات

---

## 4. 2027 University Admissions & Scholarship Abstracts

### Short Abstract (150 words — Portal / CV Summary)
AeroTwin-Sentinel X is an open-source, deterministic cyber-physical research platform I engineered to study fault and spoofing resilience in autonomous multirotor UAVs. Built as a modular-monolith Python stack (`400 Hz` RK4 6-DoF rigid-body dynamics, cascaded PID control, and multi-rate delayed stochastic sensors), the platform pairs a 9-state Extended Kalman Filter with a parallel GPS-isolated physics twin. When a hybrid `IsolationForest` and normalized-innovation detector identifies anomalous residuals, an automated safety engine quarantines the compromised channel and triggers Return-to-Home recovery. Across a 10-case deterministic ablation suite, closed-loop failover reduced position RMSE under stealth GPS drift from `6.14 m` to `0.77 m`, contained GPS replay excursions from `664.93 m` to `2.28 m` within `50 ms` (`F1 = 0.998`), and maintained a `0.000` false-positive rate in nominal flight. All runs are seeded, SQLite-hashed, and inspectable in a `Three.js` 3D workbench.

### Extended Statement Excerpt (280 words — Scholarship / Research Essay)
Autonomous aerial vehicles fail differently from pure software systems: a subtle perturbation in sensor telemetry alters physical actuator commands before conventional threshold alarms fire. To investigate this coupling without proprietary hardware dependencies, I designed and verified AeroTwin-Sentinel X from first principles on a single workstation.

At the simulation core, a classical 4th-order Runge-Kutta solver integrates 13-element quadrotor states in `NED/FRD` coordinates at `400 Hz`, separated strictly from ground-truth state leaks by multi-rate sensor models (`200 Hz` IMU, `50 Hz` barometer/magnetometer, `10 Hz` delayed GPS) with $\sqrt{\Delta t}$-scaled bias random walks and stream-isolated `PCG64` random generators. During development, testing exposed a textbook vulnerability: a `0.9 m/s` GPS ramp (`stealth_gps_drift`) was quietly absorbed into a single EKF's velocity state while keeping single-step Normalized Innovation Squared (`NIS`) within nominal bounds.

To close that observability gap, I embedded a secondary GPS-isolated 6-DoF physics twin driven solely by commanded rotor speeds inside the estimator, feeding twin-divergence and residual features to a `StandardScaler + IsolationForest` detector (`34/34` unit and closed-loop tests passing). In automated ablation benchmarks (`seed=42`), enabling sensor quarantine cut stealth-drift RMSE by `8x` (`6.14 m` to `0.77 m`) and prevented geofence breach during GPS replay (`664.93 m` to `2.28 m`, `50 ms` latency). Equally instructive was an observed limitation: IMU bias injection was isolated in `125 ms` (`F1 = 0.995`), yet dead-reckoning without optical flow still allowed a `30 m` geofence excursion—motivating my planned 2027 undergraduate research into sensor-redundant edge autonomy.
