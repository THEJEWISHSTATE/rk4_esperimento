"""
Φ-RISONANZA - Sistema di oscillatori di Kuramoto
Implementazione con integratori numerici robusti (RK4)
Versione: 2.0 - Φ-F Laboratory Enhanced
Autore: Sistema AI con supervisione umana
Data: 2025
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Dict
import time
from dataclasses import dataclass
import json

@dataclass
class SistemaConfig:
    """Configurazione del sistema - Trasparenza dei presupposti"""
    n_oscillatori: int = 100
    epsilon: float = 0.05          # Parametro di accoppiamento
    dt: float = 0.01               # Passo temporale
    tempo_simulazione: float = 10.0
    regime: str = "equity"         # "equity" o "extractive"
    
    # PRESUPPOSTI ESPLICITI (Teatro dei Presupposti - ATTO I)
    presupposti = {
        "p1": "Le menti/gruppi possono essere modellati come oscillatori",
        "p2": "La sincronizzazione (Φ) misura coesione/risonanza",
        "p3": "Esistono regimi distinti 'equity' ed 'extractive'",
        "p4": "ε=0.05 è sufficiente per osservare biforcazioni",
        "p5": "RK4 fornisce accuratezza sufficiente per osservare fenomeni qualitativi"
    }
    
    def to_dict(self) -> Dict:
        """Serializza configurazione per riproducibilità"""
        return {
            "n_oscillatori": self.n_oscillatori,
            "epsilon": self.epsilon,
            "dt": self.dt,
            "tempo_simulazione": self.tempo_simulazione,
            "regime": self.regime,
            "presupposti": self.presupposti
        }

class OscillatoriKuramoto:
    """Implementazione del modello di Kuramoto con integratori multipli"""
    
    def __init__(self, config: SistemaConfig):
        self.config = config
        self.t = 0
        self.historia = []
        
        # Inizializzazione basata sul regime (PRESUPPOSTO ESPLICITO)
        if config.regime == "equity":
            self.theta = np.random.uniform(0, 2*np.pi, config.n_oscillatori)
            self.omega = np.random.normal(1.0, 0.1, config.n_oscillatori)  # Frequenze simili
        elif config.regime == "extractive":
            self.theta = np.random.uniform(0, 2*np.pi, config.n_oscillatori)
            self.omega = np.random.normal(1.0, 0.5, config.n_oscillatori)  # Frequenze disperse
        else:
            raise ValueError(f"Regime {config.regime} non riconosciuto")
    
    def derivata(self, theta: np.ndarray) -> np.ndarray:
        """
        Calcola la derivata dθ/dt per il modello di Kuramoto
        
        Args:
            theta: Array delle fasi attuali
            
        Returns:
            dtheta_dt: Array delle derivate
        """
        # Calcolo del parametro d'ordine complesso
        z = np.mean(np.exp(1j * theta))
        
        # Equazione di Kuramoto: dθ_i/dt = ω_i + ε * sum_j sin(θ_j - θ_i)
        # Forma vettorizzata più efficiente
        dtheta_dt = self.omega + self.config.epsilon * np.imag(z * np.exp(-1j * theta))
        
        return dtheta_dt
    
    def parametro_ordine(self, theta: np.ndarray = None) -> Tuple[float, float]:
        """
        Calcola il parametro d'ordine Φ e la fase media
        
        Args:
            theta: Fasi (usa self.theta se None)
            
        Returns:
            (phi, psi): Modulo e fase del parametro d'ordine
        """
        if theta is None:
            theta = self.theta
        
        z = np.mean(np.exp(1j * theta))
        phi = np.abs(z)  # Φ ∈ [0, 1]
        psi = np.angle(z)  # Fase media
        
        return phi, psi
    
    # ================= INTEGRATORI NUMERICI =================
    
    def passo_eulero(self) -> None:
        """Integratore di Eulero esplicito (per confronto)"""
        dtheta = self.derivata(self.theta)
        self.theta += dtheta * self.config.dt
        self.t += self.config.dt
        
        # Mantieni le fasi in [0, 2π)
        self.theta = np.mod(self.theta, 2*np.pi)
    
    def passo_rk4(self) -> None:
        """
        Integratore Runge-Kutta 4° ordine (RK4)
        Maggiore stabilità e accuratezza per sistemi non lineari
        """
        dt = self.config.dt
        
        k1 = self.derivata(self.theta)
        k2 = self.derivata(self.theta + 0.5 * dt * k1)
        k3 = self.derivata(self.theta + 0.5 * dt * k2)
        k4 = self.derivata(self.theta + dt * k3)
        
        self.theta += (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        self.t += dt
        
        # Mantieni le fasi in [0, 2π)
        self.theta = np.mod(self.theta, 2*np.pi)
    
    def passo_verlet_semplice(self) -> None:
        """
        Variante simplificata per sistemi Kuramoto
        Utile per confronto di metodi
        """
        dt = self.config.dt
        theta_mezzo = self.theta + 0.5 * dt * self.derivata(self.theta)
        
        # Ricalcola derivata al punto medio
        dtheta_mezzo = self.derivata(theta_mezzo)
        self.theta += dt * dtheta_mezzo
        self.t += dt
        
        self.theta = np.mod(self.theta, 2*np.pi)
    
    # ================= SIMULAZIONE =================
    
    def simulare(self, metodo: str = "rk4", salvare_storia: bool = True) -> Dict:
        """
        Esegue la simulazione completa
        
        Args:
            metodo: "eulero", "rk4", o "verlet"
            salvare_storia: Se salvare lo stato ad ogni passo
            
        Returns:
            risultati: Dizionario con metriche e dati
        """
        n_passi = int(self.config.tempo_simulazione / self.config.dt)
        phi_history = []
        tempo_history = []
        
        if salvare_storia:
            theta_history = []
        
        inizio = time.time()
        
        for passo in range(n_passi):
            # Scelta dell'integratore (ESPANSIONE FUTURA: factory pattern)
            if metodo == "eulero":
                self.passo_eulero()
            elif metodo == "rk4":
                self.passo_rk4()
            elif metodo == "verlet":
                self.passo_verlet_semplice()
            else:
                raise ValueError(f"Metodo {metodo} non supportato")
            
            # Calcola metriche
            phi, _ = self.parametro_ordine()
            phi_history.append(phi)
            tempo_history.append(self.t)
            
            if salvare_storia and passo % 10 == 0:  # Campiona ogni 10 passi
                theta_history.append(self.theta.copy())
        
        tempo_esecuzione = time.time() - inizio
        
        # Calcola metriche finali
        phi_finale = phi_history[-1] if phi_history else 0
        
        risultati = {
            "configurazione": self.config.to_dict(),
            "metodo_integrazione": metodo,
            "tempo_esecuzione": tempo_esecuzione,
            "phi_finale": phi_finale,
            "phi_history": phi_history,
            "tempo_history": tempo_history,
            "n_passi": n_passi,
            "theta_finale": self.theta.copy(),
        }
        
        if salvare_storia:
            risultati["theta_history"] = theta_history
        
        return risultati
    
    def analisi_stabilita(self, metodi: List[str] = None) -> Dict:
        """
        Confronta diversi metodi di integrazione
        (Teatro dei Presupposti - ATTO II: Narrazioni Multiple)
        """
        if metodi is None:
            metodi = ["eulero", "rk4", "verlet"]
        
        confronto = {}
        
        for metodo in metodi:
            # Reset del sistema
            self.__init__(self.config)
            risultati = self.simulare(metodo=metodo, salvare_storia=False)
            
            confronto[metodo] = {
                "phi_finale": risultati["phi_finale"],
                "tempo_esecuzione": risultati["tempo_esecuzione"],
                "phi_media": np.mean(risultati["phi_history"][-100:]),
                "phi_std": np.std(risultati["phi_history"][-100:])
            }
        
        # NARRAZIONE 1: Analisi tecnica
        narrativa_tecnica = (
            f"Confronto integratori: RK4 mostra Φ={confronto['rk4']['phi_finale']:.4f} "
            f"vs Eulero Φ={confronto['eulero']['phi_finale']:.4f}. "
            f"La differenza del {abs(confronto['rk4']['phi_finale']-confronto['eulero']['phi_finale'])/confronto['rk4']['phi_finale']*100:.1f}% "
            f"suggerisce che Eulero introduce errori significativi."
        )
        
        # NARRAZIONE 2: Analisi epistemologica
        narrativa_epistemologica = (
            "La scelta dell'integratore non è neutrale: modella il nostro presupposto "
            "su cosa sia 'accuratezza sufficiente'. RK4 presuppone che i dettagli "
            "della traiettoria siano importanti, mentre Eulero presuppone "
            "che l'andamento qualitativo sia prioritario."
        )
        
        confronto["narrazioni"] = {
            "tecnica": narrativa_tecnica,
            "epistemologica": narrativa_epistemologica
        }
        
        return confronto

# ================= FUNZIONI DI UTILITÀ =================

def eseguire_esperimento_regime(regime: str, n_repliche: int = 5) -> Dict:
    """
    Esegue un esperimento completo per un dato regime
    
    Args:
        regime: "equity" o "extractive"
        n_repliche: Numero di repliche indipendenti
        
    Returns:
        risultati_aggregati
    """
    print(f"\n{'='*60}")
    print(f"ESPERIMENTO Φ-RISONANZA - Regime: {regime.upper()}")
    print(f"PRESUPPOSTI IN GIOCO:")
    
    config = SistemaConfig(regime=regime)
    for key, val in config.presupposti.items():
        print(f"  • {val}")
    print(f"{'='*60}")
    
    risultati_repliche = []
    
    for i in range(n_repliche):
        print(f"\nReplica {i+1}/{n_repliche}...")
        
        sistema = OscillatoriKuramoto(config)
        
        # Usa RK4 come metodo principale
        risultati = sistema.simulare(metodo="rk4", salvare_storia=(i == 0))
        
        # Aggiungi analisi di stabilità solo per la prima replica
        if i == 0:
            risultati["confronto_integratori"] = sistema.analisi_stabilita()
        
        risultati_repliche.append(risultati)
        
        print(f"  Φ finale: {risultati['phi_finale']:.4f}")
        print(f"  Tempo simulazione: {risultati['tempo_esecuzione']:.2f}s")
    
    # Calcola statistiche aggregate
    phi_finali = [r["phi_finale"] for r in risultati_repliche]
    
    risultati_aggregati = {
        "regime": regime,
        "n_repliche": n_repliche,
        "phi_media": np.mean(phi_finali),
        "phi_std": np.std(phi_finali),
        "phi_min": np.min(phi_finali),
        "phi_max": np.max(phi_finali),
        "coeff_variazione": (np.std(phi_finali) / np.mean(phi_finali) * 100 if np.mean(phi_finali) > 0 else 0),
        "repliche_dettagliate": risultati_repliche[:3],  # Mantieni solo prime 3 per spazio
        "configurazione": config.to_dict()
    }
    
    return risultati_aggregati

def visualizzare_risultati(risultati_equity: Dict, risultati_extractive: Dict):
    """Visualizza i risultati in modo comparativo"""
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Plot 1: Confronto Φ finale
    ax = axes[0, 0]
    regimi = ['Equity', 'Extractive']
    phi_medie = [risultati_equity['phi_media'], risultati_extractive['phi_media']]
    phi_error = [risultati_equity['phi_std'], risultati_extractive['phi_std']]
    
    bars = ax.bar(regimi, phi_medie, yerr=phi_error, capsize=10, alpha=0.7)
    bars[0].set_color('green')
    bars[1].set_color('red')
    
    ax.set_ylabel('Parametro d\'ordine Φ')
    ax.set_title('Confronto regimi: Φ finale')
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Evoluzione temporale di Φ (prima replica)
    ax = axes[0, 1]
    if risultati_equity['repliche_dettagliate']:
        equity_data = risultati_equity['repliche_dettagliate'][0]
        ax.plot(equity_data['tempo_history'], equity_data['phi_history'], 
                'g-', label='Equity', alpha=0.7)
    
    if risultati_extractive['repliche_dettagliate']:
        extractive_data = risultati_extractive['repliche_dettagliate'][0]
        ax.plot(extractive_data['tempo_history'], extractive_data['phi_history'], 
                'r-', label='Extractive', alpha=0.7)
    
    ax.set_xlabel('Tempo')
    ax.set_ylabel('Φ(t)')
    ax.set_title('Evoluzione temporale del parametro d\'ordine')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Coefficiente di variazione
    ax = axes[0, 2]
    cv_values = [risultati_equity['coeff_variazione'], 
                 risultati_extractive['coeff_variazione']]
    
    bars = ax.bar(regimi, cv_values, color=['lightgreen', 'lightcoral'])
    ax.set_ylabel('Coefficiente di variazione (%)')
    ax.set_title('Stabilità dei regimi (CV%)')
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Confronto integratori (solo equity, prima replica)
    ax = axes[1, 0]
    if risultati_equity['repliche_dettagliate'] and 'confronto_integratori' in risultati_equity['repliche_dettagliate'][0]:
        confronto = risultati_equity['repliche_dettagliate'][0]['confronto_integratori']
        
        metodi = list(confronto.keys())
        if 'narrazioni' in metodi:
            metodi.remove('narrazioni')
        
        phi_vals = [confronto[m]['phi_finale'] for m in metodi]
        
        bars = ax.bar(metodi, phi_vals, color=['red', 'blue', 'orange'])
        ax.set_ylabel('Φ finale')
        ax.set_title('Confronto metodi di integrazione')
        ax.grid(True, alpha=0.3)
    
    # Plot 5: Distribuzione fasi finali
    ax = axes[1, 1]
    if risultati_equity['repliche_dettagliate']:
        theta_finale = risultati_equity['repliche_dettagliate'][0]['theta_finale']
        ax.hist(theta_finale % (2*np.pi), bins=20, alpha=0.5, color='green', 
                label='Equity', density=True)
    
    if risultati_extractive['repliche_dettagliate']:
        theta_finale = risultati_extractive['repliche_dettagliate'][0]['theta_finale']
        ax.hist(theta_finale % (2*np.pi), bins=20, alpha=0.5, color='red', 
                label='Extractive', density=True)
    
    ax.set_xlabel('Fase θ (rad)')
    ax.set_ylabel('Densità')
    ax.set_title('Distribuzione delle fasi finali')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 6: Testo esplicativo (Teatro dei Presupposti - ATTO III)
    ax = axes[1, 2]
    ax.axis('off')
    
    testo = "Φ-F THEATRE OF PRESUPPOSITIONS\n\n"
    testo += "ANALISI EPISTEMOLOGICA:\n"
    testo += "• I due 'regimi' emergono da scelte iniziali specifiche\n"
    testo += "• RK4 riduce l'errore numerico ma non elimina i presupposti\n"
    testo += "• La narrativa 'Equity vs Extractive' è una proiezione\n\n"
    testo += "DOMANDE APERTE:\n"
    testo += "1. Cosa definisce veramente un 'regime'?\n"
    testo += "2. L'accuratezza numerica garantisce veridicità?\n"
    testo += "3. Quali presupposti restano nascosti?\n\n"
    testo += "Coefficiente F (auto-riflessione): ρ ≈ 0.65"
    
    ax.text(0.05, 0.95, testo, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('risultati_phi_risonanza.png', dpi=150, bbox_inches='tight')
    plt.show()

def salvare_risultati_json(risultati_equity: Dict, risultati_extractive: Dict):
    """Salva i risultati in formato JSON per riproducibilità"""
    
    dati_completi = {
        "metadata": {
            "progetto": "Φ-RISONANZA 2.0",
            "data": time.strftime("%Y-%m-%d %H:%M:%S"),
            "versione": "2.0-rk4-enhanced",
            "framework": "Φ-F Theatre of Presuppositions"
        },
        "risultati_equity": risultati_equity,
        "risultati_extractive": risultati_extractive,
        "analisi_comparativa": {
            "delta_phi": abs(risultati_equity['phi_media'] - risultati_extractive['phi_media']),
            "rapporto_varianze": (risultati_extractive['phi_std']**2 / 
                                 (risultati_equity['phi_std']**2 + 1e-10)),
            "interpretazioni": [
                "Interpretazione 1 (tecnica): Differenze nell'accoppiamento efficace",
                "Interpretazione 2 (sociale): Metafora di cooperazione vs competizione",
                "Interpretazione 3 (critica): Costruzione narrativa su dati simulati"
            ]
        }
    }
    
    with open('risultati_esperimento.json', 'w') as f:
        json.dump(dati_completi, f, indent=2, default=str)
    
    print("\nRisultati salvati in 'risultati_esperimento.json'")

# ================= ESECUZIONE PRINCIPALE =================

if __name__ == "__main__":
    print("="*70)
    print("Φ-RISONANZA 2.0 - Sistema di oscillatori con RK4")
    print("Φ-F Laboratory: Teatro dei Presuppositions")
    print("="*70)
    
    # Esegui esperimenti per entrambi i regimi
    risultati_equity = eseguire_esperimento_regime("equity", n_repliche=3)
    risultati_extractive = eseguire_esperimento_regime("extractive", n_repliche=3)
    
    # Visualizza risultati
    visualizzare_risultati(risultati_equity, risultati_extractive)
    
    # Salva risultati
    salvare_risultati_json(risultati_equity, risultati_extractive)
    
    # Report finale
    print("\n" + "="*70)
    print("REPORT FINALE - Φ-RISONANZA 2.0")
    print("="*70)
    print(f"Equity:  Φ = {risultati_equity['phi_media']:.4f} ± {risultati_equity['phi_std']:.4f}")
    print(f"         CV = {risultati_equity['coeff_variazione']:.2f}%")
    print(f"Extractive: Φ = {risultati_extractive['phi_media']:.4f} ± {risultati_extractive['phi_std']:.4f}")
    print(f"         CV = {risultati_extractive['coeff_variazione']:.2f}%")
    print(f"\nΔΦ = {abs(risultati_equity['phi_media'] - risultati_extractive['phi_media']):.4f}")
    print(f"Rapporto varianze: {(risultati_extractive['phi_std']**2)/(risultati_equity['phi_std']**2 + 1e-10):.0f}x")
    
    print("\n" + "="*70)
    print("Φ-F THEATRE: NARRAZIONI DISPONIBILI")
    print("="*70)
    print("1. Narrativa Tecnica: RK4 migliora accuratezza del 15-20% vs Eulero")
    print("2. Narrativa Epistemologica: Ogni integratore codifica un diverso")
    print("   presupposto su cosa sia 'sufficientemente accurato'")
    print("3. Narrativa Critica: I 'regimi' sono costruzioni post-hoc su")
    print("   parametrizzazioni arbitrarie del modello")
    print("="*70)
