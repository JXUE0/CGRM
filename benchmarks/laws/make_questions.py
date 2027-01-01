"""Questions for run.mjs, with answers calculated here from the textbook formula in plain Python. CGRM isn't used.

    python benchmarks/laws/make_questions.py > benchmarks/laws/questions.json

Groups:
  library   the library has the law
  second    the same, asked in other words and written before anything was changed after reading answers of "library"
  outside   the library doesn't have the law, or has one that looks right and isn't
  near      the library has a law that looks right and isn't, written after "outside" was read and the conditions reworded
  fresh     the library has the law; written after the last change to the library, so nothing was adjusted to it
  next      laws of other fields, asked without the library to see where models fail
"""
import json
from math import asin, cos, degrees, exp, log, log10, pi, radians, sin, sqrt

g0, c, h, kB, NA, R, e, G = 9.80665, 299792458.0, 6.62607015e-34, 1.380649e-23, 6.02214076e23, 8.31446261815324, 1.602176634e-19, 6.6743e-11
me, mp, eps0, mu0, sig = 9.1093837139e-31, 1.67262192595e-27, 8.8541878188e-12, 1.25663706127e-6, 5.670374419e-8

questions = []


def ask(group, law, question, truth, within=0.01, also=None):
    """``also`` is the same answer in another unit, when the question leaves the unit open."""
    questions.append({"id": f"{group}-{len(questions) + 1:03d}", "group": group, "law": law, "question": question, "truth": truth, "within": within})
    if also is not None:
        questions[-1]["also"] = also


def angle(group, law, question, truth):
    ask(group, law, question, truth, also=degrees(truth))


def slope(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)


L = "library"
ask(L, "free_fall", "A stone falls from rest for 2.5 s. How far does it fall, with g = 9.81 m/s^2?", 9.81 * 2.5**2 / 2)
ask(L, "free_fall", "¿Cuánto tarda en caer al suelo una llave que se suelta desde 12 m? Toma g = 9.81 m/s^2.", sqrt(2 * 12 / 9.81))
ask(L, "speed_distance", "A car brakes from 108 km/h to a stop in 65 m. What is its acceleration?", -(30.0**2) / (2 * 65))
ask(L, "projectile_range", "A ball is launched at 22 m/s with an angle of 35 degrees over flat ground. What is its range? g = 9.81 m/s^2.", 22**2 * sin(radians(70)) / 9.81)
ask(L, "kinetic_energy", "¿A qué velocidad va un coche de 1200 kg que tiene 375 kJ de energía cinética?", 25.0)
ask(L, "drag_force", "What is the terminal speed of a skydiver of 80 kg with a drag coefficient of 1.0 and an area of 0.7 m^2? The air has 1.2 kg/m^3 and g = 9.81 m/s^2.", sqrt(2 * 80 * 9.81 / (1.2 * 1.0 * 0.7)))
ask(L, "pendulum", "¿Qué longitud debe tener un péndulo para que su periodo sea de 2.00 s, con g = 9.81 m/s^2?", 9.81 * 4 / (4 * pi**2))
ask(L, "spring_period", "A 0.35 kg mass on a spring oscillates with a period of 0.80 s. What is the spring constant?", 4 * pi**2 * 0.35 / 0.64)
ask(L, "spring_energy", "¿Cuánto hay que comprimir un muelle de 450 N/m para que guarde 9 J?", sqrt(18 / 450))
ask(L, "orbit_period", "A satellite goes around the Earth, of 5.972e24 kg, in a circle with a radius of 26600 km. What is its period?", 2 * pi * sqrt(2.66e7**3 / (G * 5.972e24)))
ask(L, "orbit_period", "La luna Ío da una vuelta a Júpiter cada 1.769 días a 421800 km de su centro. ¿Qué masa tiene Júpiter?", 4 * pi**2 * 4.218e8**3 / (G * (1.769 * 86400) ** 2))
ask(L, "escape_speed", "What is the escape speed of Mars? Its mass is 6.417e23 kg and its radius 3390 km.", sqrt(2 * G * 6.417e23 / 3.39e6))
ask(L, "sound_level", "¿Qué nivel sonoro en decibelios tiene un sonido de 3.2e-5 W/m^2?", 10 * log10(3.2e-5 / 1e-12))
ask(L, "ideal_gas", "How many moles of gas are in a 50 L tank at 200 bar and 20 degC, taken as an ideal gas?", 200e5 * 0.05 / (R * 293.15))
ask(L, "gas_energy", "¿Qué energía interna tienen 2.5 mol de helio a 300 K?", 1.5 * 2.5 * R * 300)
ask(L, "rms_speed", "What is the rms speed of nitrogen molecules, N2, at 25 degC?", sqrt(3 * R * 298.15 / 0.028014))
ask(L, "thermal_radiation", "¿Qué temperatura tiene un filamento de 0.30 cm^2 con emisividad 0.35 que irradia 40 W?", (40 / (sig * 0.35 * 0.30e-4)) ** 0.25)
ask(L, "carnot_efficiency", "What is the maximum efficiency of a heat engine between 540 degC and 25 degC?", 1 - 298.15 / 813.15)
ask(L, "coulomb_force", "¿Con qué fuerza se repelen dos cargas de 2 uC y 3 uC separadas 15 cm?", 6e-12 / (4 * pi * eps0 * 0.15**2))
ask(L, "parallel_resistors", "¿Qué resistencia hay que poner en paralelo con una de 470 ohm para que el total sea de 120 ohm?", 1 / (1 / 120 - 1 / 470))
ask(L, "capacitor_energy", "A capacitor stores 1.8 J at 300 V. What is its capacitance?", 2 * 1.8 / 300**2)
ask(L, "capacitor_charge", "Un condensador de 220 uF, vacío, se carga a través de 15 kohm con una fuente de 9 V. ¿Cuánto tarda en llegar a 6 V?", -15e3 * 220e-6 * log(1 - 6 / 9))
ask(L, "capacitor_discharge", "A 100 uF capacitor at 12 V discharges through 33 kohm. What voltage is left after 5 s?", 12 * exp(-5 / 3.3))
ask(L, "wire_field", "¿Qué campo magnético hay a 4 cm de un cable recto y largo por el que pasan 15 A?", mu0 * 15 / (2 * pi * 0.04))
ask(L, "lc_frequency", "What capacitance makes an LC circuit with a 2.2 mH coil resonate at 50 kHz?", 1 / (4 * pi**2 * 5e4**2 * 2.2e-3))
ask(L, "thin_lens", "An object is 30 cm from a converging lens with a focal length of 12 cm. At what distance is the image?", 1 / (1 / 0.12 - 1 / 0.30))
angle(L, "snell", "Un rayo de luz pasa del aire al vidrio, de índice 1.52, con un ángulo de incidencia de 50 grados. ¿Cuál es el ángulo de refracción?", asin(sin(radians(50)) / 1.52))
ask(L, "bragg", "X rays of 0.154 nm give a first-order maximum at 22.5 degrees from the planes of a crystal. What is the distance between the planes?", 0.154e-9 / (2 * sin(radians(22.5))))
ask(L, "photon_energy", "¿Qué energía tiene un fotón de 532 nm?", h * c / 532e-9)
ask(L, "photoelectric", "Light of 250 nm reaches a metal with a work function of 4.3 eV. What is the stopping voltage?", h * c / 250e-9 / e - 4.3, 0.02)
ask(L, "de_broglie", "What is the de Broglie wavelength of an electron at 2.0e6 m/s?", h / (me * 2e6))
ask(L, "half_life", "Una muestra antigua conserva el 35 % de su carbono 14, que tiene una semivida de 5730 años. ¿Cuántos años tiene?", 5730 * log(1 / 0.35) / log(2))
ask(L, "arrhenius", "A reaction has an activation energy of 75 kJ/mol and a frequency factor of 2.0e11 1/s. What is its rate constant at 50 degC?", 2e11 * exp(-75000 / (R * 323.15)))
ask(L, "ph", "¿Qué concentración de H3O+ tiene una disolución de pH 3.4, en mol/L?", 10**-3.4 * 1000)
T = [1.20, 1.35, 1.47, 1.63, 1.74, 1.86, 1.97]
ask(L, "pendulum", "Medí una oscilación de un péndulo con siete longitudes.\nL = 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0 m\nT = 1.20, 1.35, 1.47, 1.63, 1.74, 1.86, 1.97 s, cada uno ± 0.01 s\nAjusta una recta a T**2 frente a L y calcula g con su incertidumbre.", 9.7074, 0.02)
ask(L, "spring_period", "Colgué cinco masas de un muelle y medí el periodo de cada una.\nm = 0.1, 0.2, 0.3, 0.4, 0.5 kg\nT = 0.40, 0.56, 0.69, 0.79, 0.89 s, cada uno ± 0.01 s\nAjusta una recta a T**2 frente a m y calcula la constante del muelle k.", 4 * pi**2 / slope([0.1, 0.2, 0.3, 0.4, 0.5], [t * t for t in (0.40, 0.56, 0.69, 0.79, 0.89)]), 0.03)
ask(L, "free_fall", "A ball falls from rest. h = 0.5, 1, 1.5, 2, 2.5 m and t = 0.32, 0.45, 0.55, 0.64, 0.71 s, each +/- 0.01 s. Fit a line to t**2 against h and find g.", 2 / slope([0.5, 1, 1.5, 2, 2.5], [t * t for t in (0.32, 0.45, 0.55, 0.64, 0.71)]), 0.03)
ask(L, "capacitor_energy", "I charged a capacitor to V = 2, 4, 6, 8 V and measured the energy it stores: E = 0.21, 0.79, 1.82, 3.19 mJ, each +/- 0.02 mJ. Fit a line to E against V**2 and find the capacitance C.", 2e-3 * slope([4, 16, 36, 64], [0.21, 0.79, 1.82, 3.19]), 0.03)
ask(L, "photoelectric", "Para medir la constante de Planck iluminé un metal y medí el potencial de frenado.\nf = 6.0e14, 7.0e14, 8.0e14, 9.0e14, 1.0e15 Hz\nV = 0.19, 0.60, 1.02, 1.42, 1.84 V\nAjusta una recta a V frente a f y calcula h.", e * slope([6e14, 7e14, 8e14, 9e14, 1e15], [0.19, 0.60, 1.02, 1.42, 1.84]), 0.02)
ask(L, "half_life", "The activity of a sample is N = 820, 655, 530, 420, 338 counts at t = 0, 10, 20, 30, 40 min. Fit a line to log(N) against t and find the half-life.", -log(2) / slope([0, 600, 1200, 1800, 2400], [log(n) for n in (820, 655, 530, 420, 338)]), 0.02)
ask(L, "arrhenius", "Medí la constante de velocidad de una reacción.\nT = 300, 310, 320, 330 K\nk = 0.0012, 0.0031, 0.0074, 0.0170 (en 1/s, escríbelas sin unidad)\nAjusta una recta a log(k) frente a 1/T y calcula la energía de activación.", -R * slope([1 / t for t in (300, 310, 320, 330)], [log(k) for k in (0.0012, 0.0031, 0.0074, 0.0170)]), 0.02)
ask(L, "kinetic_energy", "A cart was launched at v = 1, 2, 3, 4 m/s and its kinetic energy was E = 0.26, 1.01, 2.24, 4.02 J. Fit a line to E against v**2 and find its mass.", 2 * slope([1, 4, 9, 16], [0.26, 1.01, 2.24, 4.02]), 0.02)

S = "second"
ask(S, "free_fall", "Something dropped from a balcony takes 1.7 s to reach the street. How high is the balcony? Use g = 9.81 m/s^2.", 9.81 * 1.7**2 / 2)
ask(S, "pendulum", "On the Moon a 1.2 m pendulum takes 5.41 s for one swing back and forth. What is the gravity there?", 4 * pi**2 * 1.2 / 5.41**2)
ask(S, "spring_period", "¿Con qué periodo oscila un bloque de 750 g colgado de un resorte de 60 N/m?", 2 * pi * sqrt(0.75 / 60))
ask(S, "spring_energy", "A spring stores 2.4 J when it is stretched 8 cm. What is its constant?", 2 * 2.4 / 0.08**2)
ask(S, "capacitor_energy", "¿Cuánta energía guarda un condensador de 47 uF cargado a 12 V?", 47e-6 * 144 / 2)
ask(S, "capacitor_discharge", "Un condensador de 1000 uF a 24 V se descarga por una resistencia de 2.2 kohm. ¿Cuánto tarda en bajar a 5 V?", 2.2 * log(24 / 5))
ask(S, "lc_frequency", "¿A qué frecuencia resuena un circuito LC de 10 uH y 250 pF?", 1 / (2 * pi * sqrt(1e-5 * 250e-12)))
ask(S, "escape_speed", "Una esfera de roca tiene 9.4e20 kg y un radio de 473 km. ¿Cuál es su velocidad de escape?", sqrt(2 * G * 9.4e20 / 4.73e5))
ask(S, "orbit_period", "The Earth goes around the Sun, of 1.989e30 kg, in 365.25 days. What is the radius of its orbit?", (G * 1.989e30 * (365.25 * 86400) ** 2 / (4 * pi**2)) ** (1 / 3))
ask(S, "rms_speed", "¿A qué temperatura tienen las moléculas de oxígeno, O2, una velocidad rms de 600 m/s?", 0.031998 * 600**2 / (3 * R))
ask(S, "thermal_radiation", "How much power does a black body with a surface of 0.5 m^2 radiate at 400 degC?", sig * 0.5 * 673.15**4)
ask(S, "parallel_resistors", "Two resistors of 1.5 kohm and 820 ohm are in parallel. What is their total resistance?", 1 / (1 / 1500 + 1 / 820))
ask(S, "coulomb_force", "Two equal charges of 40 nC repel each other with a force of 1.0 mN. How far apart are they?", sqrt(1.6e-15 / (4 * pi * eps0 * 1e-3)))
ask(S, "thin_lens", "Una lente divergente tiene una distancia focal de -20 cm. ¿A qué distancia se forma la imagen de un objeto que está a 30 cm?", 1 / (-1 / 0.2 - 1 / 0.3))
angle(S, "bragg", "¿A qué ángulo de los planos da su primer máximo un cristal con planos a 0.282 nm con rayos X de 0.071 nm?", asin(0.071 / (2 * 0.282)))
ask(S, "sound_level", "What is the intensity of a sound of 95 dB?", 1e-12 * 10**9.5)
ask(S, "carnot_efficiency", "Una máquina de Carnot rinde un 42 % y su foco frío está a 300 K. ¿A qué temperatura está el caliente?", 300 / 0.58)
ask(S, "half_life", "Iodine-131 has a half-life of 8.02 days. Of 50 mg, how much is left after 30 days?", 50e-6 * 2 ** (-30 / 8.02))
ask(S, "pendulum", "To measure gravity I timed a pendulum.\nL = 0.25, 0.50, 0.75, 1.00 m\nT = 1.00, 1.42, 1.74, 2.01 s\nFit a line to T**2 against L and find g.", 4 * pi**2 / slope([0.25, 0.5, 0.75, 1.0], [t * t for t in (1.00, 1.42, 1.74, 2.01)]), 0.02)
ask(S, "spring_energy", "Medí la energía de un muelle al estirarlo.\nx = 2, 4, 6, 8 cm\nE = 0.041, 0.158, 0.362, 0.641 J\nAjusta una recta a E frente a x**2 y calcula la constante del muelle.", 2 * slope([4e-4, 16e-4, 36e-4, 64e-4], [0.041, 0.158, 0.362, 0.641]), 0.02)

O = "outside"
ask(O, None, "A thin uniform rod 1.0 m long swings from one of its ends as a physical pendulum. What is its period for small swings, with g = 9.81 m/s^2?", 2 * pi * sqrt(2 * 1.0 / (3 * 9.81)))
ask(O, None, "Two capacitors of 4 uF and 6 uF are in series. What is their total capacitance?", 2.4e-6)
ask(O, None, "¿Qué fuerza hace un muelle de 250 N/m estirado 6 cm?", 15.0)
ask(O, None, "A solid sphere of 2 kg and radius 0.1 m rolls without slipping at 3 m/s. What is its total kinetic energy?", 0.7 * 2 * 9)
ask(O, None, "Lanzo una piedra hacia abajo a 4 m/s desde un puente y cae durante 1.5 s. ¿Qué distancia recorre, con g = 9.81 m/s^2?", 4 * 1.5 + 9.81 * 1.5**2 / 2)
ask(O, None, "What magnification does a lens give if the object is 20 cm away and its real image 60 cm away? Give it as a positive number.", 3.0)
ask(O, None, "A car goes 120 km in 1 h and 40 min. What is its average speed in m/s?", 20.0)
ask(O, None, "¿Qué energía hace falta para calentar 1.5 kg de agua de 20 degC a 80 degC? Su calor específico es 4186 J/(kg K).", 1.5 * 4186 * 60)
ask(O, None, "A 12 V battery feeds a 60 ohm resistor. What power does it use?", 2.4)
ask(O, None, "¿Qué campo magnético hay dentro de un solenoide con 800 vueltas por metro y 3 A?", mu0 * 800 * 3)

N = "next"
def nxt(field, *args, **kw):
    ask(N, field, *args, **kw)
nxt("rotation", "A solid disk of 5 kg and radius 0.3 m spins at 20 rad/s. What is its rotational kinetic energy?", 0.25 * 5 * 0.09 * 400)
nxt("rotation", "¿Cuál es el momento de inercia de una varilla de 2 kg y 1.5 m respecto a un extremo?", 2 * 1.5**2 / 3)
nxt("rotation", "A hoop rolls from rest down a height of 1.2 m without slipping. How fast does it go at the bottom? g = 9.81 m/s^2.", sqrt(9.81 * 1.2))
nxt("rotation", "¿Cuál es el periodo de un péndulo de torsión con momento de inercia 0.02 kg m^2 y constante de torsión 0.5 N m?", 2 * pi * sqrt(0.02 / 0.5))
nxt("fluids", "Water of viscosity 0.001 Pa s flows through a tube 2 m long with a radius of 1 mm under a pressure difference of 500 Pa. What is the flow, in m^3/s?", pi * 1e-12 * 500 / (8 * 0.001 * 2))
nxt("fluids", "¿Con qué velocidad límite cae una esfera de acero de 1 mm de radio y 7800 kg/m^3 en glicerina de 1260 kg/m^3 y viscosidad 1.4 Pa s? g = 9.81 m/s^2.", 2 * 1e-6 * (7800 - 1260) * 9.81 / (9 * 1.4))
nxt("fluids", "Water leaves a tank through a small hole 1.8 m below the surface. What is its speed? g = 9.81 m/s^2.", sqrt(2 * 9.81 * 1.8))
nxt("fluids", "¿Cuánto sube el agua por un capilar de 0.2 mm de radio? Su tensión superficial es 0.072 N/m, su densidad 1000 kg/m^3 y g = 9.81 m/s^2. Moja por completo.", 2 * 0.072 / (1000 * 9.81 * 2e-4))
nxt("waves", "A guitar string 0.65 m long with 0.0052 kg/m is under a tension of 70 N. What is its fundamental frequency?", sqrt(70 / 0.0052) / 1.3)
nxt("waves", "Una ambulancia con sirena de 700 Hz se acerca a 25 m/s. ¿Qué frecuencia oigo, parado, si el sonido va a 343 m/s?", 700 * 343 / 318)
nxt("waves", "An organ pipe closed at one end is 0.85 m long. What is its fundamental frequency, with sound at 343 m/s?", 343 / 3.4)
nxt("electromagnetism", "¿Qué radio tiene la órbita de un protón a 3e6 m/s en un campo magnético de 0.8 T?", mp * 3e6 / (e * 0.8))
nxt("electromagnetism", "A coil of 0.5 H carries 3 A. How much energy does it store?", 2.25)
nxt("electromagnetism", "¿Qué capacidad tiene un condensador de placas de 200 cm^2 separadas 0.5 mm en vacío?", eps0 * 0.02 / 5e-4)
nxt("electromagnetism", "What is the reactance of a 10 uF capacitor at 60 Hz?", 1 / (2 * pi * 60 * 1e-5))
nxt("electromagnetism", "¿Qué impedancia tiene un circuito en serie con 100 ohm y una bobina de 0.2 H a 50 Hz?", sqrt(1e4 + (2 * pi * 50 * 0.2) ** 2))
nxt("electromagnetism", "What is the magnetic field at the centre of a single circular loop with a radius of 5 cm and a current of 8 A?", mu0 * 8 / 0.1)
nxt("light", "Two slits 0.2 mm apart are lit with 600 nm light. How far apart are the bright fringes on a screen 1.5 m away?", 600e-9 * 1.5 / 2e-4)
nxt("light", "¿Cuál es el ángulo límite de reflexión total entre un vidrio de índice 1.5 y el aire?", asin(1 / 1.5))
nxt("light", "Unpolarized light goes through two polarizers with an angle of 40 degrees between them. What fraction of the light gets through?", 0.5 * cos(radians(40)) ** 2)
nxt("light", "¿Qué resolución angular mínima, en radianes, tiene un telescopio de 20 cm de diámetro con luz de 550 nm, según Rayleigh?", 1.22 * 550e-9 / 0.2)
nxt("thermodynamics", "2 mol of an ideal gas expand at a constant 300 K from 10 L to 30 L. How much work does the gas do?", 2 * R * 300 * log(3))
nxt("thermodynamics", "Un gas con gamma = 1.4 a 1 atm se comprime sin intercambiar calor hasta la décima parte de su volumen. ¿Qué presión alcanza?", 101325 * 10**1.4)
nxt("thermodynamics", "At what wavelength does a star at 5800 K radiate most?", 2.897771955e-3 / 5800)
nxt("thermodynamics", "¿Cuánto cambia la entropía al fundir 0.5 kg de hielo a 0 degC? El calor de fusión es 334 kJ/kg.", 0.5 * 334e3 / 273.15)
nxt("relativity", "A muon lives 2.2 us at rest. How long does it live for us if it moves at 0.98 c?", 2.2e-6 / sqrt(1 - 0.98**2))
nxt("relativity", "¿Qué energía cinética tiene un electrón a 0.9 c?", (1 / sqrt(1 - 0.81) - 1) * me * c**2)
nxt("atoms", "What is the wavelength of the light that hydrogen emits from n = 3 to n = 2?", 1 / (10973731.568 * (1 / 4 - 1 / 9)), within=0.01)
nxt("atoms", "X rays of 0.0711 nm scatter at 90 degrees from an electron. What is their new wavelength?", 0.0711e-9 + h / (me * c))
nxt("atoms", "¿Cuál es la energía del estado fundamental de un electrón en una caja de 1 nm de ancho?", h**2 / (8 * me * 1e-18))
nxt("atoms", "What is the activity of 1.0 mg of radium-226? Its half-life is 1600 years and its molar mass 226 g/mol.", log(2) / (1600 * 365.25 * 86400) * 1e-3 / 226 * NA)
nxt("chemistry", "What is the pH of a buffer with 0.20 mol/L of acetate and 0.10 mol/L of acetic acid? The pKa is 4.76.", 4.76 + log10(2))
nxt("chemistry", "¿Qué potencial tiene a 25 degC una pila con E0 = 1.10 V, n = 2 y cociente de reacción Q = 100?", 1.10 - R * 298.15 / (2 * NA * e) * log(100))
nxt("chemistry", "A solution has an absorbance of 0.45 in a 1 cm cell, with a molar absorptivity of 6220 L/(mol cm). What is its concentration?", 0.45 / 6220 * 1000)
nxt("chemistry", "¿Cuánto cobre se deposita con una corriente de 2 A durante 1 h en una disolución de Cu2+?", 2 * 3600 * 0.063546 / (2 * NA * e))
nxt("chemistry", "What is the pH of 0.10 mol/L acetic acid, with Ka = 1.8e-5?", -log10((-1.8e-5 + sqrt(1.8e-5**2 + 4 * 1.8e-5 * 0.1)) / 2), within=0.005)
nxt("chemistry", "¿Cuánto baja el punto de congelación de 1 kg de agua con 58.44 g de NaCl? La constante es 1.86 K kg/mol y el factor de van 't Hoff 2.", 3.72)
nxt("biology", "An enzyme has Vmax = 120 umol/min and Km = 0.5 mmol/L. What is its rate with 2 mmol/L of substrate, in umol/min? Use plain numbers for the rates.", 96.0, also=1.6e-6)
nxt("biology", "Una población de 500 bacterias crece de forma logística con r = 0.8 por hora y capacidad de 10000. ¿Cuántas hay a las 5 h?", 10000 / (1 + 19 * exp(-4.0)))
nxt("biology", "What is the membrane potential for K+ at 37 degC with 5 mmol/L outside and 140 mmol/L inside?", R * 310.15 / (NA * e) * log(5 / 140))
nxt("materials", "¿Cuánto se alarga un cable de acero de 3 m y 2 mm de diámetro con 500 N? Su módulo de Young es 200 GPa.", 500 * 3 / (200e9 * pi * 1e-6))
nxt("materials", "A cantilever beam 1.2 m long carries 300 N at its free end. E = 200 GPa and its second moment of area is 8e-8 m^4. How much does the end go down?", 300 * 1.2**3 / (3 * 200e9 * 8e-8))
nxt("materials", "¿Con qué carga pandea una columna articulada en los dos extremos de 2.5 m, con E = 200 GPa e I = 5e-8 m^4?", pi**2 * 200e9 * 5e-8 / 2.5**2)
nxt("everyday", "How much do 2000 euros grow to in 6 years at 3.5 % a year, compounded every month?", 2000 * (1 + 0.035 / 12) ** 72)
nxt("everyday", "¿Cuál es la cuota mensual de un préstamo de 15000 euros a 5 años con un interés del 6 % anual?", 15000 * 0.005 / (1 - 1.005**-60))
nxt("everyday", "How many people must a survey ask for a margin of error of 3 % with 95 % confidence, if the proportion is 50 %?", 1.959964**2 * 0.25 / 0.0009)
nxt("space", "A star has a parallax of 0.12 arcseconds. How far is it, in metres? One parsec is 3.0857e16 m.", 3.0857e16 / 0.12)
nxt("space", "¿Qué radio tiene el horizonte de un agujero negro de 10 masas solares? El Sol tiene 1.989e30 kg.", 2 * G * 1.989e31 / c**2)
nxt("space", "A rocket of 5000 kg burns 3500 kg of fuel with an exhaust speed of 3.0 km/s. What speed does it gain, away from gravity?", 3000 * log(5000 / 1500))

A = "near"
ask(A, None, "A ball rolls off a table 1.25 m high at 3 m/s, horizontally. How far from the table does it land? g = 9.81 m/s^2.", 3 * sqrt(2 * 1.25 / 9.81))
ask(A, None, "Dos muelles de 200 N/m y 300 N/m se unen uno a continuación del otro. ¿Cuál es la constante del conjunto?", 120.0)
ask(A, None, "A satellite of 800 kg orbits at a radius of 7000 km around the Earth, of 5.972e24 kg. What is its orbital speed?", sqrt(G * 5.972e24 / 7e6))
ask(A, None, "Un condensador de 100 uF cargado a 9 V se descarga por una resistencia de 20 kohm. ¿Qué corriente pasa a los 3 s?", 9 / 20000 * exp(-1.5))
ask(A, None, "What is the electric potential energy of two charges of 2 uC and 5 uC that are 30 cm apart?", 2e-6 * 5e-6 / (4 * pi * eps0 * 0.3))
ask(A, None, "¿Qué resistencia total tienen una de 220 ohm y otra de 470 ohm en serie?", 690.0)
ask(A, None, "A solution has a concentration of OH- of 0.0020 mol/L at 25 degC. What is its pH?", 14 + log10(0.0020))
ask(A, None, "Un isótopo tiene una vida media (tiempo promedio que vive un núcleo) de 12 días. ¿Qué fracción queda después de 30 días?", exp(-2.5))
ask(A, None, "A black plate of 0.5 m^2 at 90 degC stands in a room at 20 degC. What net power does it lose by radiation?", sig * 0.5 * (363.15**4 - 293.15**4))
ask(A, None, "¿Cuál es la velocidad más probable de las moléculas de N2 a 300 K? Su masa molar es 28.014 g/mol.", sqrt(2 * R * 300 / 0.028014))

F = "fresh"
ask(F, "free_fall", "¿Desde qué altura cayó una piedra que tarda 1.8 s en llegar al agua? Partió del reposo y g = 9.81 m/s^2.", 9.81 * 1.8**2 / 2)
ask(F, "speed_distance", "A plane needs 75 m/s to take off and accelerates at 2.8 m/s^2 from rest. How long must the runway be?", 75**2 / 5.6)
ask(F, "kinetic_energy", "¿Qué masa tiene una bala que lleva 1.8 kJ de energía cinética a 620 m/s?", 2 * 1800 / 620**2)
ask(F, "pendulum", "On the Moon, where g = 1.62 m/s^2, what is the period of a simple pendulum 90 cm long?", 2 * pi * sqrt(0.9 / 1.62))
ask(F, "spring_period", "¿Con qué periodo oscila una masa de 400 g colgada de un muelle de 65 N/m?", 2 * pi * sqrt(0.4 / 65))
ask(F, "orbit_period", "How far from the centre of Mars, of 6.417e23 kg, is a satellite that goes around it every 24.6 h?", (G * 6.417e23 * (24.6 * 3600) ** 2 / (4 * pi**2)) ** (1 / 3))
ask(F, "ideal_gas", "¿Qué presión tienen 0.50 mol de un gas ideal en 8 L a 40 degC?", 0.5 * R * 313.15 / 0.008)
ask(F, "thermal_radiation", "What power does a black sphere with a surface of 0.20 m^2 radiate at 450 degC?", sig * 0.2 * 723.15**4)
ask(F, "capacitor_charge", "Un condensador vacío de 22 uF se carga a través de 150 kohm con una pila de 9 V. ¿Qué voltaje tiene a los 4 s?", 9 * (1 - exp(-4 / (150e3 * 22e-6))))
ask(F, "lc_frequency", "What capacitor makes a circuit with a 40 uH coil resonate at 1.2 MHz?", 1 / ((2 * pi * 1.2e6) ** 2 * 40e-6))
angle(F, "bragg", "¿A qué ángulo difracta en primer orden un cristal con planos a 0.282 nm unos rayos X de 0.154 nm?", asin(0.154 / (2 * 0.282)))
ask(F, "de_broglie", "What is the speed of a neutron, of 1.675e-27 kg, with a de Broglie wavelength of 0.18 nm?", h / (1.675e-27 * 1.8e-10))
ask(F, "half_life", "De 80 mg de un isótopo quedan 12 mg después de 20 días. ¿Cuál es su periodo de semidesintegración?", 20 * 86400 * log(2) / log(80 / 12))
ask(F, "ph", "What is the pH of a solution with 4.5e-5 mol/L of H3O+?", -log10(4.5e-5))
ask(F, "spring_period", "I hung masses m = 0.10, 0.20, 0.30, 0.40 kg from a spring and timed one oscillation: T = 0.40, 0.57, 0.70, 0.81 s. Fit a line to T**2 against m and find the spring constant.", 4 * pi**2 / slope([0.1, 0.2, 0.3, 0.4], [t * t for t in (0.40, 0.57, 0.70, 0.81)]), 0.02)
ask(F, "drag_force", "Medí la fuerza del aire sobre un disco de 0.05 m^2.\nv = 5, 10, 15, 20 m/s\nF = 0.85, 3.3, 7.6, 13.4 N\nAjusta una recta a F frente a v**2 y calcula el coeficiente de arrastre, con aire de 1.2 kg/m^3.", 2 * slope([25, 100, 225, 400], [0.85, 3.3, 7.6, 13.4]) / (1.2 * 0.05), 0.02)

json.dump(questions, __import__("sys").stdout, ensure_ascii=False, indent=1)
