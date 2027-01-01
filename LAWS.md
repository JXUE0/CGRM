# Known laws

`law()` writes the formula of a law, solved for what you ask, and the engine calculates it with its units and uncertainty.

```
law(pendulum, g, L=L, T=T)             the name, what you want, and the values
g = law(pendulum, L=L, T=T)            the only symbol without a value is what you want
f = fit_line(L, T**2)
law(pendulum, g, f)                    from the slope of a line
law("swinging weight")                 without values: which laws are near those words
```

- **Nothing is assumed.** A name, symbol, value or unit that is missing or wrong is an error that says what to write. Only constants of nature, such as `h`, have a value of their own. A plain `0` is 0 of any unit, except a temperature.
- **The result says which formula was used and when it holds,** in `notes`.
- **The unit of a slope and its axes say which line it is.** If the axes are the other way round, the slope is inverted and the note says so.
- **Angles** go up to 90 deg. Declare them with `"unit":"deg"`.

## Which laws are here

The first ones are those whose mistake the units can't show: a factor such as 1/2 or 4π², an exponential, or a sum of inverses. `F = m*a` isn't here, because any other product of a mass and an acceleration is the same formula. `m*v**2` for the kinetic energy has the right unit and is wrong.

Each law has a worked example from its source in [`tests/laws_cases.json`](tests/laws_cases.json), and every symbol and line is checked against the others in [`tests/test_laws.py`](tests/test_laws.py).

### Motion

| Law | Formula | Symbols | Line | Holds for |
| :--- | :--- | :--- | :--- | :--- |
| `free_fall` | `d = g*t**2/2` | `d` distance fallen, m<br>`t` time, s<br>`g` gravity, m/s^2 | `d` against `t**2` gives g | Dropped from rest, not thrown, and without air resistance. <br>*OpenStax, University Physics 1, 3.5* |
| `speed_distance` | `v = sqrt(v0**2 + 2*a*d)` | `v` final speed, m/s<br>`v0` initial speed, m/s<br>`a` acceleration, m/s^2<br>`d` distance, m | `v**2` against `d` gives a | Constant acceleration along a straight line; a is negative when it brakes. <br>*OpenStax, University Physics 1, 3.4* |
| `projectile_range` | `R = v0**2*sin(2*angle)/g` | `R` range, m<br>`v0` launch speed, m/s<br>`angle` launch angle above the horizontal<br>`g` gravity, m/s^2 | `R` against `v0**2` gives g | Lands at the height it was launched from, without air resistance. Two angles give the same range, a and 90 deg - a; the smaller one is calculated. <br>*OpenStax, University Physics 1, 4.3* |
| `kinetic_energy` | `E = m*v**2/2` | `E` kinetic energy, J<br>`m` mass, kg<br>`v` speed, m/s | `E` against `v**2` gives m | A body that moves without turning, far below the speed of light; one that rolls or spins has more. <br>*OpenStax, University Physics 1, 7.2* |
| `drag_force` | `F = rho*v**2*Cd*A/2` | `F` drag force, N<br>`Cd` drag coefficient<br>`rho` density of the fluid, kg/m^3<br>`v` speed, m/s<br>`A` area facing the flow, m^2 | `F` against `v**2` gives Cd, rho, A | Empirical: a large body at moderate or high speed, with the Cd measured for its shape. At the terminal speed F is the weight, m*g. <br>*OpenStax, University Physics 1, 6.4* |

### Oscillations

| Law | Formula | Symbols | Line | Holds for |
| :--- | :--- | :--- | :--- | :--- |
| `pendulum` | `T = 2*pi*sqrt(L/g)` | `T` period of one full swing, s<br>`L` length, m<br>`g` gravity, m/s^2 | `T**2` against `L` gives g | Small swings, under about 15 deg, of a small weight on a light string, not of a rod or a plate. T is one full swing: divide the time of several by their number. <br>*OpenStax, University Physics 1, 15.4* |
| `spring_period` | `T = 2*pi*sqrt(m/k)` | `T` period, s<br>`m` mass, kg<br>`k` spring constant, N/m | `T**2` against `m` gives k | A spring that follows Hooke's law, with a mass far below m and no friction. <br>*OpenStax, University Physics 1, 15.1* |
| `spring_energy` | `E = k*x**2/2` | `E` elastic energy, J<br>`k` spring constant, N/m<br>`x` stretch from its natural length, m | `E` against `x**2` gives k | A spring that follows Hooke's law; x is measured from its natural length. <br>*OpenStax, University Physics 1, 8.1* |

### Gravity

| Law | Formula | Symbols | Line | Holds for |
| :--- | :--- | :--- | :--- | :--- |
| `orbit_period` | `T = 2*pi*sqrt(a**3/(G_grav*M))` | `T` period, s<br>`a` radius of the orbit, from the centre of M, m<br>`M` mass of the body in the centre, kg | `T**2` against `a**3` gives M | The body that orbits is far lighter than M. In an ellipse, a is half of its long axis. a is not the altitude: add the radius of the planet. <br>*OpenStax, University Physics 1, 13.4* |
| `escape_speed` | `v = sqrt(2*G_grav*M/R)` | `v` escape speed, m/s<br>`M` mass of the body, kg<br>`R` starting distance from its centre, m |  | Without air and without engines after the launch. <br>*OpenStax, University Physics 1, 13.3* |

### Sound

| Law | Formula | Symbols | Line | Holds for |
| :--- | :--- | :--- | :--- | :--- |
| `sound_level` | `level = 10*log10(I/I0)` | `level` sound level in decibels, as a plain number<br>`I` intensity, W/m^2 |  | Level in air, relative to the threshold of hearing, I0 = 1e-12 W/m^2. <br>*OpenStax, University Physics 1, 17.3* |

### Heat and gases

| Law | Formula | Symbols | Line | Holds for |
| :--- | :--- | :--- | :--- | :--- |
| `ideal_gas` | `P = n*R_gas*T/V` | `P` absolute pressure, Pa<br>`V` volume, m^3<br>`n` amount, mol<br>`T` absolute temperature, K | `P` against `T` gives V, n | A gas of low density, far from becoming liquid. P is absolute: add the air pressure to what a gauge shows. <br>*OpenStax, University Physics 2, 2.1* |
| `gas_energy` | `E = 3*n*R_gas*T/2` | `E` internal energy, J<br>`n` amount, mol<br>`T` absolute temperature, K |  | An ideal gas of single atoms, such as He or Ar. Air and other molecules hold more. <br>*OpenStax, University Physics 2, 2.2* |
| `rms_speed` | `v = sqrt(3*R_gas*T/M)` | `v` rms speed, m/s<br>`T` absolute temperature, K<br>`M` molar mass, kg/mol | `v**2` against `T` gives M | An ideal gas. <br>*OpenStax, University Physics 2, 2.2* |
| `thermal_radiation` | `P = sigma_sb*e*A*T**4` | `P` power emitted, W<br>`e` emissivity, 1 for a black body<br>`A` area of the surface, m^2<br>`T` absolute temperature, K | `P` against `T**4` gives e, A | What the surface emits, not its net loss. For the net loss, subtract the same law with the temperature of the surroundings. <br>*OpenStax, University Physics 2, 1.6* |
| `carnot_efficiency` | `eff = 1 - Tc/Th` | `eff` efficiency, from 0 to 1<br>`Tc` absolute temperature of the cold side, K<br>`Th` absolute temperature of the hot side, K |  | The most that any engine between the two temperatures can reach; a real one gives less. <br>*OpenStax, University Physics 2, 4.5* |

### Electricity

| Law | Formula | Symbols | Line | Holds for |
| :--- | :--- | :--- | :--- | :--- |
| `coulomb_force` | `F = q1*q2/(4*pi*eps_0*r**2)` | `F` force, negative when it attracts, N<br>`q1` one charge, C<br>`q2` the other charge, C<br>`r` distance between them, m | `F` against `1/r**2` gives q1, q2 | The force, not the energy, between charges at rest in vacuum or air, far smaller than their distance. <br>*OpenStax, University Physics 2, 5.3* |
| `parallel_resistors` | `R = 1/(1/R1 + 1/R2)` | `R` total resistance, ohm<br>`R1` one resistance, ohm<br>`R2` the other resistance, ohm |  | Two resistors side by side between the same two points. For a third one, use the law again with this result as R1. <br>*OpenStax, University Physics 2, 10.2* |
| `capacitor_energy` | `E = C*V**2/2` | `E` stored energy, J<br>`C` capacitance, F<br>`V` voltage, V | `E` against `V**2` gives C | A capacitance that does not change with the voltage. <br>*OpenStax, University Physics 2, 8.3* |
| `capacitor_charge` | `V = Vs*(1 - exp(-t/(R*C)))` | `V` voltage of the capacitor after t, V<br>`Vs` voltage of the source, V<br>`t` time, s<br>`R` resistance, ohm<br>`C` capacitance, F |  | The capacitor starts empty and charges through R. <br>*OpenStax, University Physics 2, 10.5* |
| `capacitor_discharge` | `V = V0*exp(-t/(R*C))` | `V` voltage after t, V<br>`V0` initial voltage, V<br>`t` time, s<br>`R` resistance, ohm<br>`C` capacitance, F | `log(V/V0)` against `t` gives R, C | The capacitor discharges through R alone; the current is V/R. <br>*OpenStax, University Physics 2, 10.5* |
| `wire_field` | `B = mu_0*I/(2*pi*r)` | `B` magnetic field, T<br>`I` current, A<br>`r` distance from the wire, m | `B` against `I` gives r<br>`B` against `1/r` gives I | One straight wire, not a coil, far longer than r, in air or vacuum. <br>*OpenStax, University Physics 2, 12.2* |
| `lc_frequency` | `f = 1/(2*pi*sqrt(L*C))` | `f` frequency, Hz<br>`L` inductance, H<br>`C` capacitance, F | `1/f**2` against `C` gives L | Little resistance in the circuit. <br>*OpenStax, University Physics 2, 14.5* |

### Light

| Law | Formula | Symbols | Line | Holds for |
| :--- | :--- | :--- | :--- | :--- |
| `thin_lens` | `f = 1/(1/do + 1/di)` | `f` focal length, negative if it diverges, m<br>`do` distance to the object, m<br>`di` distance to the image, negative if virtual, m |  | A lens far thinner than the distances; the image is di/do times as tall as the object. A negative di is a virtual image, on the side of the object. <br>*OpenStax, University Physics 3, 2.4* |
| `snell` | `n1 = n2*sin(a2)/sin(a1)` | `n1` index of the first medium<br>`a1` angle in the first medium, from the perpendicular<br>`n2` index of the second medium<br>`a2` angle in the second medium, from the perpendicular |  | Angles measured from the perpendicular to the surface. No result means that all the light is reflected. <br>*OpenStax, University Physics 3, 1.3* |
| `bragg` | `n = 2*d*sin(angle)/lam` | `n` order, 1 for the first<br>`lam` wavelength, m<br>`d` distance between the planes, m<br>`angle` angle between the ray and the planes |  | The angle is measured from the planes, not from their perpendicular. Diffractometers give twice the angle. <br>*OpenStax, University Physics 3, 4.6* |

### Atoms

| Law | Formula | Symbols | Line | Holds for |
| :--- | :--- | :--- | :--- | :--- |
| `photon_energy` | `E = h_planck*c_0/lam` | `E` energy of one photon, J<br>`lam` wavelength in vacuum, m |  | Energy of a single photon. <br>*OpenStax, University Physics 3, 6.2* |
| `photoelectric` | `V = (h*f - phi)/e_charge` | `V` stopping voltage, V<br>`f` frequency of the light, c_0/wavelength, Hz<br>`phi` work function, J<br>`h` Planck constant, J*s | `V` against `f` gives h<br>`e_charge*V` against `f` gives h | The fastest electrons, whose energy is e_charge*V. A negative V means that no electron leaves the metal. <br>*OpenStax, University Physics 3, 6.2* |
| `de_broglie` | `lam = h_planck/(m*v)` | `lam` wavelength, m<br>`m` mass, kg<br>`v` speed, m/s | `lam` against `1/v` gives m | Speeds far below that of light. <br>*OpenStax, University Physics 3, 6.5* |
| `half_life` | `N = N0*2**(-t/T_half)` | `N` amount or activity left after t<br>`N0` initial amount or activity, in the same unit<br>`t` time, s<br>`T_half` half-life, s | `log(N)` against `t` gives T_half | One isotope, with many atoms left, and no background in the counts; the mean life is T_half/log(2). <br>*OpenStax, University Physics 3, 10.3* |

### Chemistry

| Law | Formula | Symbols | Line | Holds for |
| :--- | :--- | :--- | :--- | :--- |
| `arrhenius` | `k = A*exp(-Ea/(R_gas*T))` | `k` rate constant<br>`A` frequency factor, in the unit of k<br>`Ea` activation energy, J/mol<br>`T` absolute temperature, K | `log(k)` against `1/T` gives Ea | Empirical: one reaction step, in the range of temperatures that was measured. <br>*OpenStax, Chemistry 2e, 12.5* |
| `ph` | `pH = -log10(c/c0)` | `pH` pH, a plain number<br>`c` concentration of H3O+ ions, mol/L |  | c is that of H3O+, not of OH-, in a dilute solution, below about 0.1 mol/L. It equals that of the acid only if the acid is strong. <br>*OpenStax, Chemistry 2e, 14.2* |

## Adding a law

Add it to `src/cgrm/laws.json` and copy the file to `cgrm-rs/src/laws.json`. It needs:

- **`symbols`:** the first one is what the law is usually written for. `also` has other names for it, and `hint` what to write when it has no value.
- **`solve`:** a formula for every symbol. If one has two solutions, `holds` says which one is given.
- **`lines`:** the plots that are straight, and what their slope gives. Two lines of a law can't have the same units.
- **`holds`:** when it is true, with the most important condition first, because a model reads that part before it uses the law. An empirical law says so, with its range.
- **`about` and `hints`:** words of a question that is about it, in English and Spanish, in lower case and without accents. At least one word of `about` has to be in the question. `hints` only put a law before another.
- **`source`,** and an example in `tests/laws_cases.json` with a published result, not one calculated from the same formula.

Then run `python scripts/write_laws_table.py`.

## What can't be here yet

A law that needs an integral, a differential equation or a table of values, and a concept with nothing to calculate.
