"""
Threat-intelligence corpus for Agent 4's retrieval-augmented reasoning.

Ships an offline, curated subset of MITRE ATT&CK Enterprise techniques and
CVE advisories relevant to network-observable intrusions, and can be extended
with the full ATT&CK Enterprise STIX 2.x bundle (``enterprise-attack.json`` from
https://github.com/mitre-attack/attack-stix-data) via ``ThreatKnowledgeBase.from_stix``.

Technique / CVE descriptions are concise paraphrases written for retrieval,
annotated with network-level indicators so that behavioural evidence can be
matched against them.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger("ids.knowledge")


@dataclass(frozen=True)
class KnowledgeDocument:
    doc_id: str                 # e.g. "T1498.001" or "CVE-2023-44487"
    kind: str                   # "attack-technique" | "cve"
    title: str
    tactic: str
    text: str
    related_classes: tuple = field(default_factory=tuple)

    @property
    def content(self) -> str:
        return f"{self.doc_id} {self.title}. Tactic: {self.tactic}. {self.text}"


_TECHNIQUES: List[KnowledgeDocument] = [
    KnowledgeDocument("T1498", "attack-technique", "Network Denial of Service", "Impact",
        "Adversaries exhaust the network bandwidth of a target so that legitimate users cannot reach services. "
        "Indicators: volumetric flood, very high packet rate, high byte rate, bandwidth exhaustion, many sources "
        "converging on a single destination host.", ("DDoS", "DoS")),
    KnowledgeDocument("T1498.001", "attack-technique", "Network Denial of Service: Direct Network Flood", "Impact",
        "High-volume traffic is sent directly at the target from one or many systems, frequently a botnet, using "
        "SYN, UDP or ICMP floods. Indicators: syn flood half-open connections, tiny packets, very short flows, "
        "high packet rate, many distributed sources, destination receiving flood of connections.", ("DDoS",)),
    KnowledgeDocument("T1498.002", "attack-technique", "Network Denial of Service: Reflection Amplification", "Impact",
        "Spoofed requests to third-party reflectors (DNS, NTP, memcached, SSDP) produce amplified responses "
        "towards the victim. Indicators: udp flood, large responses from many reflector sources, high byte rate.",
        ("DDoS",)),
    KnowledgeDocument("T1499", "attack-technique", "Endpoint Denial of Service", "Impact",
        "Adversaries degrade the availability of a service by exhausting host or application resources rather "
        "than raw bandwidth. Indicators: single source, repeated requests to one web service, resource exhaustion.",
        ("DoS",)),
    KnowledgeDocument("T1499.002", "attack-technique", "Endpoint Denial of Service: Service Exhaustion Flood", "Impact",
        "Floods of protocol requests (for example HTTP GET/POST floods such as Hulk or GoldenEye) exhaust a "
        "network service. Indicators: high connection frequency burst from one source to http port 80, many "
        "forward packets, repeated connection attempts same service, high packet rate.", ("DoS",)),
    KnowledgeDocument("T1499.003", "attack-technique", "Endpoint Denial of Service: Application Exhaustion Flood", "Impact",
        "Requests that hold application resources open, such as slow-rate slowloris or slowhttptest attacks that "
        "keep connections alive with partial requests. Indicators: long-lived persistent connection slow, idle "
        "keep-alive slow rate connection, few packets, low byte rate, single source.", ("DoS",)),
    KnowledgeDocument("T1583.005", "attack-technique", "Acquire Infrastructure: Botnet", "Resource Development",
        "Adversaries rent or build networks of compromised systems to launch distributed operations such as "
        "DDoS. Indicators: many distributed sources botnet distributed denial, synchronised traffic.", ("DDoS",)),
    KnowledgeDocument("T1046", "attack-technique", "Network Service Discovery", "Discovery",
        "Adversaries enumerate services listening on remote hosts via port scanning. Indicators: many distinct "
        "destination ports scanned service discovery, very short flows, connection resets rejected probes closed "
        "ports, syn probes with small tcp window scanning tool.", ("PortScan",)),
    KnowledgeDocument("T1595.001", "attack-technique", "Active Scanning: Scanning IP Blocks", "Reconnaissance",
        "Sweeps across address ranges to find live hosts and open ports prior to targeting. Indicators: many "
        "distinct destination hosts contacted by the source, single packet probes, rejected connections.",
        ("PortScan",)),
    KnowledgeDocument("T1595.002", "attack-technique", "Active Scanning: Vulnerability Scanning", "Reconnaissance",
        "Automated probing of exposed services for known vulnerabilities, often against web servers. Indicators: "
        "many requests to http services, varied payloads, short sessions, rejected connections.",
        ("PortScan", "WebAttack")),
    KnowledgeDocument("T1110.001", "attack-technique", "Brute Force: Password Guessing", "Credential Access",
        "Systematic guessing of passwords against authentication services such as SSH, FTP, RDP or web login "
        "forms (e.g. Patator, Hydra). Indicators: authentication service ssh ftp login, repeated connection "
        "attempts same service password guessing, uniform session size, high connection frequency burst.",
        ("BruteForce",)),
    KnowledgeDocument("T1110.003", "attack-technique", "Brute Force: Password Spraying", "Credential Access",
        "A small set of common passwords is tried against many accounts to avoid lockouts. Indicators: "
        "authentication service ssh ftp login, repeated connection attempts spread over time.", ("BruteForce",)),
    KnowledgeDocument("T1190", "attack-technique", "Exploit Public-Facing Application", "Initial Access",
        "Exploitation of weaknesses in internet-facing applications: SQL injection, cross-site scripting, command "
        "injection, web login brute force. Indicators: large request payload injection to http port 80, "
        "unusual request sizes, moderate session duration, single external source.", ("WebAttack",)),
    KnowledgeDocument("T1210", "attack-technique", "Exploitation of Remote Services", "Lateral Movement",
        "Exploiting vulnerable internal services (SMB, RDP) to move laterally after initial access. Indicators: "
        "internal host to internal host, remote services smb rdp lateral movement, long sessions.",
        ("Infiltration",)),
    KnowledgeDocument("T1021.002", "attack-technique", "Remote Services: SMB/Windows Admin Shares", "Lateral Movement",
        "Use of SMB admin shares with valid or stolen credentials for lateral movement and tool transfer. "
        "Indicators: remote services smb rdp lateral movement on port 445, large data transfer, long-lived "
        "persistent connection.", ("Infiltration",)),
    KnowledgeDocument("T1021.001", "attack-technique", "Remote Services: Remote Desktop Protocol", "Lateral Movement",
        "Interactive RDP sessions to internal hosts using valid accounts. Indicators: remote services smb rdp "
        "lateral movement on port 3389, long sessions, bidirectional traffic.", ("Infiltration",)),
    KnowledgeDocument("T1041", "attack-technique", "Exfiltration Over C2 Channel", "Exfiltration",
        "Stolen data is sent over the existing command-and-control channel. Indicators: large data transfer "
        "exfiltration, long-lived persistent connection, outbound https to rare external host.",
        ("Infiltration", "Botnet")),
    KnowledgeDocument("T1071.001", "attack-technique", "Application Layer Protocol: Web Protocols", "Command and Control",
        "Command-and-control traffic blends into HTTP/HTTPS. Indicators: periodic beaconing regular interval, "
        "small uniform payloads, regular timing, repeated connections to one external host.", ("Botnet",)),
    KnowledgeDocument("T1571", "attack-technique", "Non-Standard Port", "Command and Control",
        "C2 over a port not normally associated with the protocol (for example HTTP on 8080). Indicators: "
        "non-standard port command and control, periodic beaconing regular interval.", ("Botnet",)),
]

_CVES: List[KnowledgeDocument] = [
    KnowledgeDocument("CVE-2023-44487", "cve", "HTTP/2 Rapid Reset", "Impact",
        "HTTP/2 stream cancellation abuse allowing request floods that exhaust servers; exploited in record "
        "DDoS campaigns in 2023. Indicators: high packet rate, many distributed sources, http flood.", ("DDoS", "DoS")),
    KnowledgeDocument("CVE-2007-6750", "cve", "Apache HTTP Server slowloris", "Impact",
        "Partial HTTP requests keep worker connections open, exhausting the server (slowloris). Indicators: "
        "idle keep-alive slow rate connection, long-lived persistent connection slow.", ("DoS",)),
    KnowledgeDocument("CVE-2011-3192", "cve", "Apache HTTP Server byte-range DoS (Apache Killer)", "Impact",
        "Overlapping Range headers cause excessive memory use in Apache httpd. Indicators: repeated requests to "
        "http port 80 from one source, resource exhaustion.", ("DoS",)),
    KnowledgeDocument("CVE-2013-5211", "cve", "NTP monlist amplification", "Impact",
        "The ntpd monlist feature returns large responses to small spoofed queries, enabling reflection "
        "amplification DDoS. Indicators: udp flood, reflection amplification, many reflector sources.", ("DDoS",)),
    KnowledgeDocument("CVE-2018-1000115", "cve", "Memcached UDP amplification", "Impact",
        "Memcached exposed over UDP allows massive reflection amplification. Indicators: udp flood, very high "
        "byte rate towards victim.", ("DDoS",)),
    KnowledgeDocument("CVE-2018-15473", "cve", "OpenSSH username enumeration", "Credential Access",
        "OpenSSH response differences reveal valid usernames, typically preceding password guessing. "
        "Indicators: authentication service ssh ftp login, repeated connection attempts.", ("BruteForce",)),
    KnowledgeDocument("CVE-2021-44228", "cve", "Apache Log4j2 JNDI remote code execution (Log4Shell)", "Initial Access",
        "Attacker-controlled strings in logged request fields trigger JNDI lookups and code execution. "
        "Indicators: large request payload injection to http services.", ("WebAttack",)),
    KnowledgeDocument("CVE-2014-6271", "cve", "GNU Bash environment variable injection (Shellshock)", "Initial Access",
        "Crafted environment variables, e.g. via CGI HTTP headers, execute arbitrary commands. Indicators: "
        "request payload injection to http port 80.", ("WebAttack",)),
    KnowledgeDocument("CVE-2017-0144", "cve", "Microsoft SMBv1 remote code execution (EternalBlue)", "Lateral Movement",
        "SMBv1 flaw enabling remote code execution, widely used for worm-like lateral movement. Indicators: "
        "remote services smb lateral movement on port 445.", ("Infiltration",)),
    KnowledgeDocument("CVE-2019-0708", "cve", "Remote Desktop Services remote code execution (BlueKeep)", "Lateral Movement",
        "Pre-authentication RCE in RDP. Indicators: remote services rdp lateral movement on port 3389.",
        ("Infiltration",)),
    KnowledgeDocument("CVE-2020-1472", "cve", "Netlogon elevation of privilege (Zerologon)", "Privilege Escalation",
        "Cryptographic flaw in Netlogon lets an attacker take over a domain controller from the internal "
        "network. Indicators: internal host to internal host, remote services.", ("Infiltration",)),
]

# --- additional techniques / advisories covering the CIC-UNSW-NB15 taxonomy --------------------
_TECHNIQUES += [
    KnowledgeDocument("T1219", "attack-technique", "Remote Access Software", "Command and Control",
        "Legitimate or illicit remote-access tooling (including implanted backdoors) gives an interactive channel "
        "into the network. Indicators: persistent inbound or outbound session on an uncommon port, interactive "
        "data push, long sessions, non-standard port command and control.", ("Backdoor",)),
    KnowledgeDocument("T1203", "attack-technique", "Exploitation for Client Execution", "Execution",
        "Software vulnerabilities are exploited to run attacker code, frequently delivered as shellcode in a "
        "crafted payload. Indicators: large request payload injection, short sessions carrying binary payloads, "
        "single exploit attempt per connection.", ("Exploits", "Shellcode")),
    KnowledgeDocument("T1059", "attack-technique", "Command and Scripting Interpreter", "Execution",
        "Adversaries abuse shells and interpreters to execute commands after exploitation, e.g. a bind or "
        "reverse shell spawned by shellcode. Indicators: interactive data push, small bidirectional packets, "
        "uncommon port.", ("Shellcode", "Backdoor")),
    KnowledgeDocument("T1499.004", "attack-technique", "Endpoint Denial of Service: Application or System Exploitation",
        "Impact", "Malformed or randomised input crashes a service, as produced by protocol fuzzers. Indicators: "
        "many short connections with varied request payload sizes to one service, connection resets, irregular "
        "bursts.", ("Fuzzers", "DoS")),
    KnowledgeDocument("T1600", "attack-technique", "Weaken Encryption", "Defense Evasion",
        "Attacks against cryptographic primitives such as block ciphers and their modes reduce the protection of "
        "traffic. Indicators: high volume of uniform small requests to one service, repeated connection attempts "
        "same service, dns udp traffic.", ("Generic",)),
    KnowledgeDocument("T1557", "attack-technique", "Adversary-in-the-Middle", "Credential Access",
        "Adversaries position themselves between endpoints to intercept or manipulate traffic, often to downgrade "
        "encryption. Indicators: repeated short sessions, protocol downgrade, dns udp anomalies.", ("Generic",)),
    KnowledgeDocument("T1040", "attack-technique", "Network Sniffing", "Discovery",
        "Passive capture of traffic to harvest credentials or cryptographic material.", ("Generic", "Analysis")),
    KnowledgeDocument("T1590", "attack-technique", "Gather Victim Network Information", "Reconnaissance",
        "Collection of topology, addressing and DNS information about the target. Indicators: many distinct "
        "destination hosts contacted by the source, dns udp queries, single packet probes.", ("Reconnaissance",)),
    KnowledgeDocument("T1570", "attack-technique", "Lateral Tool Transfer", "Lateral Movement",
        "Self-propagating code or tooling is copied between internal systems, as with network worms. Indicators: "
        "internal host to internal host, remote services smb lateral movement, large data transfer, many distinct "
        "destination hosts contacted by the source.", ("Worms",)),
]
_CVES += [
    KnowledgeDocument("CVE-2016-2183", "cve", "SWEET32 birthday attack on 64-bit block ciphers", "Credential Access",
        "Long-lived TLS/SSH sessions using 64-bit block ciphers (3DES, Blowfish) leak plaintext via birthday "
        "collisions. Indicators: long-lived persistent connection, large data transfer, weak block cipher.",
        ("Generic",)),
    KnowledgeDocument("CVE-2014-3566", "cve", "SSL 3.0 CBC padding oracle (POODLE)", "Credential Access",
        "Protocol downgrade to SSL 3.0 enables a padding-oracle attack on CBC block-cipher mode. Indicators: "
        "repeated short sessions, protocol downgrade.", ("Generic",)),
    KnowledgeDocument("CVE-2014-0160", "cve", "OpenSSL TLS heartbeat over-read (Heartbleed)", "Credential Access",
        "Malformed heartbeat requests read process memory; discovered by protocol fuzzing. Indicators: malformed "
        "requests, short sessions, large responses.", ("Fuzzers", "Exploits", "DoS")),
    KnowledgeDocument("CVE-2024-3094", "cve", "xz-utils liblzma supply-chain backdoor", "Persistence",
        "Malicious code in xz/liblzma 5.6.0-5.6.1 hooks sshd authentication, giving a remote backdoor. "
        "Indicators: authentication service ssh, unusual remote access sessions.", ("Backdoor",)),
]

_EXTRA_RELATED: Dict[str, tuple] = {
    "T1046": ("Reconnaissance", "Analysis"), "T1595.001": ("Reconnaissance",),
    "T1595.002": ("Fuzzers", "Analysis", "Reconnaissance"), "T1190": ("Exploits", "Fuzzers", "Shellcode", "Analysis"),
    "T1210": ("Exploits", "Worms"), "T1021.002": ("Worms",), "T1071.001": ("Backdoor",), "T1571": ("Backdoor",),
    "CVE-2017-0144": ("Worms", "Exploits", "Shellcode"), "CVE-2021-44228": ("Exploits",),
    "CVE-2014-6271": ("Exploits", "Shellcode"), "CVE-2018-15473": ("Reconnaissance", "Analysis"),
}
_TECHNIQUES = [replace(d, related_classes=tuple(dict.fromkeys(d.related_classes + _EXTRA_RELATED.get(d.doc_id, ()))))
               for d in _TECHNIQUES]
_CVES = [replace(d, related_classes=tuple(dict.fromkeys(d.related_classes + _EXTRA_RELATED.get(d.doc_id, ()))))
         for d in _CVES]

# Prior mapping canonical class -> ATT&CK techniques (weights sum to 1 per class).
CLASS_TECHNIQUE_PRIOR: Dict[str, Dict[str, float]] = {
    "DoS": {"T1499.002": 0.55, "T1499.003": 0.30, "T1499": 0.15},
    "DDoS": {"T1498.001": 0.55, "T1498": 0.20, "T1498.002": 0.15, "T1583.005": 0.10},
    "PortScan": {"T1046": 0.60, "T1595.001": 0.30, "T1595.002": 0.10},
    "BruteForce": {"T1110.001": 0.75, "T1110.003": 0.25},
    "WebAttack": {"T1190": 0.80, "T1595.002": 0.20},
    "Infiltration": {"T1021.002": 0.35, "T1210": 0.25, "T1041": 0.25, "T1021.001": 0.15},
    "Botnet": {"T1071.001": 0.50, "T1571": 0.30, "T1041": 0.20},
    "BENIGN": {},
    # CIC-UNSW-NB15 taxonomy
    "Analysis": {"T1046": 0.40, "T1595.002": 0.40, "T1190": 0.20},
    "Backdoor": {"T1219": 0.40, "T1571": 0.35, "T1071.001": 0.25},
    "Exploits": {"T1190": 0.50, "T1210": 0.30, "T1203": 0.20},
    "Fuzzers": {"T1595.002": 0.45, "T1499.004": 0.35, "T1190": 0.20},
    "Generic": {"T1600": 0.50, "T1557": 0.30, "T1040": 0.20},
    "Reconnaissance": {"T1046": 0.40, "T1595.001": 0.35, "T1590": 0.25},
    "Shellcode": {"T1203": 0.40, "T1059": 0.30, "T1190": 0.30},
    "Worms": {"T1210": 0.50, "T1570": 0.30, "T1021.002": 0.20},
}

# Response playbooks used as "resolution" outcomes of historical incidents.
RESOLUTION_PLAYBOOK: Dict[str, List[str]] = {
    "BENIGN": ["Closed as false positive after analyst review; no action required.",
               "Benign business traffic confirmed with asset owner; tuned alert threshold."],
    "DoS": ["Rate-limited offending source at WAF and enabled HTTP flood protection on the web tier.",
            "Blocked attacker IP at perimeter; lowered keep-alive timeout to mitigate slow-rate exhaustion."],
    "DDoS": ["Activated upstream DDoS scrubbing and SYN cookies; geo-filtered botnet sources.",
             "Diverted traffic to scrubbing centre via BGP; enabled per-source rate limiting at the edge."],
    "PortScan": ["Blocked scanning source at the firewall and verified no exposed unintended services.",
                 "Added scanner to threat-intel blocklist; hardened host firewall on targeted subnet."],
    "BruteForce": ["Locked targeted accounts, enforced MFA and fail2ban on SSH/FTP; blocked source IP.",
                   "Disabled password authentication for SSH, rotated credentials and blocked source."],
    "WebAttack": ["Deployed WAF virtual patch for injection payloads and patched vulnerable web application.",
                  "Sanitised input handling, blocked source IP and reviewed web logs for compromise."],
    "Infiltration": ["Isolated compromised host, reset domain credentials and performed full forensic triage.",
                     "Quarantined endpoint via EDR, blocked lateral SMB/RDP and hunted for persistence."],
    "Botnet": ["Sinkholed C2 domain, blocked C2 IP and re-imaged infected hosts.",
               "Blocked beaconing to C2 server on 8080 and remediated infected endpoints via EDR."],
    "Analysis": ["Blocked probing source and reviewed exposed services and mail relays for abuse.",
                 "Added source to blocklist; hardened HTML/file upload handling on targeted host."],
    "Backdoor": ["Isolated host, removed persistence implant and blocked the remote-access channel.",
                 "Killed backdoor listener, rotated credentials and re-imaged the compromised system."],
    "Exploits": ["Applied vendor patch / virtual patch for the exploited service and hunted for post-exploitation.",
                 "Blocked exploit source at IPS and verified integrity of the targeted application."],
    "Fuzzers": ["Rate-limited source and added input validation; confirmed service stability after crash triage.",
                "Blocked fuzzing source at WAF/IPS and filed robustness defect with service owner."],
    "Generic": ["Disabled weak block ciphers / legacy protocol versions and rotated affected session keys.",
                "Enforced modern TLS cipher suites and blocked the offending source."],
    "Reconnaissance": ["Blocked reconnaissance source and reduced externally exposed services.",
                       "Added scanner to threat-intel blocklist and tightened DNS/ICMP exposure."],
    "Shellcode": ["Contained target host via EDR, collected memory image and patched the injected service.",
                  "Blocked payload signature at IPS and verified no shell was spawned on the target."],
    "Worms": ["Segmented affected subnet, blocked propagation ports (SMB/RPC) and patched vulnerable hosts.",
              "Quarantined infected hosts and deployed emergency patch to stop lateral propagation."],
}
GENERIC_RESOLUTIONS: List[str] = ["Escalated to Tier-2 analyst for manual triage.",
                                  "Contained source pending investigation."]


class ThreatKnowledgeBase:
    """Container for ATT&CK technique and CVE documents."""

    def __init__(self, documents: Optional[List[KnowledgeDocument]] = None) -> None:
        self.documents: List[KnowledgeDocument] = list(documents) if documents is not None else _TECHNIQUES + _CVES
        self._by_id = {d.doc_id: d for d in self.documents}

    def __len__(self) -> int:
        return len(self.documents)

    def get(self, doc_id: str) -> Optional[KnowledgeDocument]:
        return self._by_id.get(doc_id)

    @property
    def techniques(self) -> List[KnowledgeDocument]:
        return [d for d in self.documents if d.kind == "attack-technique"]

    @property
    def cves(self) -> List[KnowledgeDocument]:
        return [d for d in self.documents if d.kind == "cve"]

    def cves_for_class(self, cls: str) -> List[KnowledgeDocument]:
        return [d for d in self.cves if cls in d.related_classes]

    def extend_from_stix(self, path: str | Path) -> int:
        """Merge techniques from an ATT&CK STIX 2.x bundle (curated docs keep precedence)."""
        p = Path(path)
        if not p.exists():
            logger.warning("ATT&CK STIX bundle not found at %s - using curated corpus only", p)
            return 0
        bundle = json.loads(p.read_text(encoding="utf-8"))
        added = 0
        for obj in bundle.get("objects", []):
            if obj.get("type") != "attack-pattern" or obj.get("revoked") or obj.get("x_mitre_deprecated"):
                continue
            ext = next((r for r in obj.get("external_references", []) if r.get("source_name") == "mitre-attack"), None)
            if not ext or ext.get("external_id") in self._by_id:
                continue
            tactics = ", ".join(k.get("phase_name", "").replace("-", " ").title()
                                for k in obj.get("kill_chain_phases", []) if k.get("kill_chain_name") == "mitre-attack")
            doc = KnowledgeDocument(ext["external_id"], "attack-technique", obj.get("name", ""), tactics or "Unknown",
                                    (obj.get("description") or "")[:1500])
            self.documents.append(doc)
            self._by_id[doc.doc_id] = doc
            added += 1
        logger.info("Loaded %d additional ATT&CK techniques from %s", added, p)
        return added
