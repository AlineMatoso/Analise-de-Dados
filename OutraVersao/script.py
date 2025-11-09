import re
from typing import List, Dict

def parse_fasta_headers(file_content: str) -> List[Dict]:
    """
    Extrai atributos dos headers do arquivo FASTA
    """
    entries = []
    lines = file_content.split('\n')
    
    current_entry = {}
    sequence_lines = []
    
    for line in lines:
        if line.startswith('>'):
            # Salva a entrada anterior se existir
            if current_entry:
                current_entry['sequence'] = ''.join(sequence_lines)
                entries.append(current_entry)
            
            # Parse do novo header
            header = line[1:].strip()
            current_entry = parse_header(header)
            sequence_lines = []
        elif line.strip():
            sequence_lines.append(line.strip())
    
    # Adiciona a última entrada
    if current_entry:
        current_entry['sequence'] = ''.join(sequence_lines)
        entries.append(current_entry)
    
    return entries

def parse_header(header: str) -> Dict:
    """
    Parseia um header individual extraindo todos os atributos
    """
    # Padrão regex para capturar os componentes
    pattern = r'^(\S+)\s+(\S+)\s+(\([^)]+\))\s+(.*?)\s+\{(.*?)\s+\[TaxId:\s*(\d+)\]\}'
    match = re.match(pattern, header)
    
    if match:
        return {
            'id': match.group(1),
            'structural_class': match.group(2),
            'chain': match.group(3),
            'description': match.group(4),
            'organism': match.group(5),
            'tax_id': match.group(6)
        }
    else:
        # Fallback para headers que não seguem o padrão exato
        return {'raw_header': header, 'sequence': ''}

# Exemplo de uso
def analyze_database(entries: List[Dict]):
    """
    Analisa estatísticas do banco de dados
    """
    print(f"Total de sequências: {len(entries)}")
    
    # Organismos únicos
    organisms = set(entry.get('organism', 'Unknown') for entry in entries)
    print(f"Organismos únicos: {len(organisms)}")
    
    # Classes estruturais únicas
    structural_classes = set(entry.get('structural_class', 'Unknown') for entry in entries)
    print(f"Classes estruturais: {structural_classes}")
    
    # Distribuição por cadeia
    chains = {}
    for entry in entries:
        chain = entry.get('chain', 'Unknown')
        chains[chain] = chains.get(chain, 0) + 1
    print(f"Distribuição por cadeia: {chains}")

# Executar a extração
if __name__ == "__main__":
    with open('seu_arquivo.fa', 'r') as f:
        content = f.read()
    
    entries = parse_fasta_headers(content)
    
    # Exibir primeiras entradas
    for i, entry in enumerate(entries[:5]):
        print(f"\n--- Entrada {i+1} ---")
        for key, value in entry.items():
            if key != 'sequence':  # Não mostrar sequência completa
                print(f"{key}: {value}")
        print(f"Tamanho da sequência: {len(entry.get('sequence', ''))}")
    
    # Análise geral
    analyze_database(entries)