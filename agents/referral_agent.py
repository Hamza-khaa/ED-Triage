import heapq
import json
import math
import os
from dataclasses import dataclass, field

# ─── Haversine Distance (km) ────────────────────────────────────────────────
EARTH_RADIUS_KM = 6371.0

def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance between two GPS points in km."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))

# ─── Load Hospital Database ─────────────────────────────────────────────────
_DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'hospitals.json')

def _load_hospitals():
    with open(_DATA_PATH, 'r') as f:
        data = json.load(f)
    return data['clinic_location'], data['hospitals']

CLINIC, HOSPITALS = _load_hospitals()

# ─── ESI → Required Specialties ─────────────────────────────────────────────
ESI_REQUIRED_SPECIALTIES = {
    1: ['ICU', 'Trauma', 'Cardiac_Cath'],
    2: ['Cardiology', 'Neurology', 'Pulmonology', 'Internal_Medicine'],
    3: ['General_Surgery', 'Internal_Medicine', 'Emergency'],
    4: ['Emergency'],       # minor — any ED will do
    5: ['Emergency'],       # non-urgent
}

AVG_CITY_SPEED_KMH = 40  # average city driving speed for ETA

# ─── A* Node ────────────────────────────────────────────────────────────────
@dataclass(order=True)
class AStarNode:
    f_score: float
    g_score: float = field(compare=False)
    node: str = field(compare=False)
    path: list = field(compare=False, default_factory=list)


class ReferralAgent:
    """A* Search Agent: Finds nearest hospital with required specialty using Haversine distance."""

    def __init__(self):
        self.clinic = CLINIC
        self.hospitals = {h['id']: h for h in HOSPITALS}

    def process(self, state: dict) -> dict:
        esi_level = state.get('esi_level', 3)
        icd_codes = state.get('icd_codes', [])

        # ESI 4-5: can be managed at clinic
        if esi_level >= 4:
            referral = {
                'destination': 'Clinic (Self-manage)',
                'hospital_name': self.clinic['name'],
                'pathway': [self.clinic['name']],
                'distance_km': 0.0,
                'eta_minutes': 0,
                'specialties': [],
                'phone': '',
                'address': self.clinic['address'],
                'urgency_routing': 'ROUTINE',
                'algorithm': 'A* Haversine',
                'alternative': None,
                'lat': self.clinic['lat'],
                'lng': self.clinic['lng'],
            }
            return {
                'referral': referral,
                'agents_completed': state.get('agents_completed', []) + ['referral'],
            }

        required = self._determine_required_specialties(esi_level, icd_codes)
        eligible = self._filter_eligible(required)

        if not eligible:
            eligible = list(self.hospitals.values())  # fallback: consider all

        results = self._astar_search(eligible)

        if results:
            best = results[0]
            alt = results[1] if len(results) > 1 else None
            dist_km = best['distance_km']
            referral = {
                'destination': best['name'],
                'hospital_name': best['name'],
                'pathway': [self.clinic['name'], best['name']],
                'distance_km': round(dist_km, 2),
                'eta_minutes': max(1, round(dist_km / AVG_CITY_SPEED_KMH * 60)),
                'specialties': best['specialties'],
                'phone': best['phone'],
                'address': best['address'],
                'urgency_routing': 'STAT' if esi_level <= 1 else ('URGENT' if esi_level == 2 else 'ROUTINE'),
                'algorithm': 'A* Haversine',
                'alternative': {
                    'name': alt['name'],
                    'distance_km': round(alt['distance_km'], 2),
                    'eta_minutes': max(1, round(alt['distance_km'] / AVG_CITY_SPEED_KMH * 60)),
                } if alt else None,
                'lat': best['lat'],
                'lng': best['lng'],
            }
        else:
            referral = {
                'destination': 'PIMS (fallback)',
                'hospital_name': 'PIMS - Pakistan Institute of Medical Sciences',
                'pathway': [self.clinic['name'], 'PIMS'],
                'distance_km': 0.0,
                'eta_minutes': 0,
                'specialties': [],
                'phone': '051-9261170',
                'address': 'G-8/3, Islamabad',
                'urgency_routing': 'STAT',
                'algorithm': 'A* Haversine (fallback)',
                'alternative': None,
                'lat': 33.6951,
                'lng': 73.0486,
            }

        return {
            'referral': referral,
            'agents_completed': state.get('agents_completed', []) + ['referral'],
        }

    # ── Determine required specialties from ESI + ICD codes ──────────────
    def _determine_required_specialties(self, esi_level, icd_codes):
        required = set(ESI_REQUIRED_SPECIALTIES.get(esi_level, ['Emergency']))

        for icd in icd_codes:
            code = icd.get('code', '')
            if code.startswith('I'):
                required.add('Cardiology')
                if esi_level <= 2:
                    required.add('Cardiac_Cath')
            elif code.startswith('G') or code == 'I64':
                required.add('Neurology')
            elif code.startswith('J'):
                required.add('Pulmonology')
            elif code.startswith('S') or code.startswith('T14'):
                required.add('Trauma')
                required.add('General_Surgery')

        return required

    # ── Filter hospitals that have at least one required specialty ────────
    def _filter_eligible(self, required):
        eligible = []
        for h in self.hospitals.values():
            hospital_specs = set(h['specialties'])
            if required & hospital_specs:  # intersection — has at least one match
                eligible.append(h)
        return eligible

    # ── A* search over geographic hospital graph ─────────────────────────
    def _astar_search(self, eligible):
        """
        A* with Haversine: finds hospitals sorted by real distance.
        - g(n) = Haversine distance from clinic to hospital n
        - h(n) = 0 (since clinic→hospital is direct, h=0 keeps it admissible)
        - Congestion penalty: +5 km equivalent if hospital >80% occupied
        """
        open_set = []
        results = []
        visited = set()

        # Build graph: clinic connects to all eligible hospitals
        clinic_lat, clinic_lng = self.clinic['lat'], self.clinic['lng']

        for h in eligible:
            dist = haversine(clinic_lat, clinic_lng, h['lat'], h['lng'])

            # Congestion penalty
            if h.get('current_occupancy', 0) > 0.80:
                dist += 5.0  # +5 km penalty for near-capacity hospitals

            heapq.heappush(open_set, AStarNode(
                f_score=dist,
                g_score=dist,
                node=h['id'],
                path=[self.clinic['name'], h['name']],
            ))

        while open_set and len(results) < 3:
            current = heapq.heappop(open_set)
            if current.node in visited:
                continue
            visited.add(current.node)

            h = self.hospitals[current.node]
            results.append({
                'id': h['id'],
                'name': h['name'],
                'distance_km': current.g_score,
                'specialties': h['specialties'],
                'phone': h['phone'],
                'address': h['address'],
                'lat': h['lat'],
                'lng': h['lng'],
            })

        return results
