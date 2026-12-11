import requests
import json
import re
from collections import Counter, defaultdict
from datetime import datetime

class LTXModelAnalyzer:
    def __init__(self):
        self.model_variants = {
            'ltx-video': ['2b', '8b'],  # Different parameter sizes
            'resolutions': ['512x512', '768x768', '1024x1024', '1024x576', '576x1024'],
            'types': ['base', 'inpainting', 'img2vid', 'vid2vid']
        }
        self.results = defaultdict(int)
        
    def search_comfyui_workflows(self):
        """Search GitHub for ComfyUI workflows using LTX models"""
        print("Searching GitHub for ComfyUI LTX workflows...")
        
        headers = {'Accept': 'application/vnd.github.v3+json'}
        
        # Search queries for different LTX variants
        search_queries = [
            'ltx comfyui workflow extension:json',
            'lightricks comfyui extension:json',
            'ltx-video comfyui extension:json'
        ]
        
        workflow_data = []
        
        for query in search_queries:
            url = f"https://api.github.com/search/code?q={query}&per_page=100"
            
            try:
                response = requests.get(url, headers=headers)
                if response.status_code == 200:
                    data = response.json()
                    workflow_data.extend(data.get('items', []))
            except Exception as e:
                print(f"Error searching GitHub: {e}")
                
        return workflow_data
    
    def analyze_workflow_content(self, workflow_url):
        """Analyze a specific workflow file for LTX model details"""
        try:
            # Convert GitHub URL to raw content URL
            raw_url = workflow_url.replace('github.com', 'raw.githubusercontent.com')
            raw_url = raw_url.replace('/blob/', '/')
            
            response = requests.get(raw_url)
            if response.status_code == 200:
                content = response.text
                
                # Look for model specifications
                # Check for resolution patterns
                resolution_patterns = [
                    r'resolution["\s:]+(\d+x\d+)',
                    r'width["\s:]+(\d+).*height["\s:]+(\d+)',
                    r'size["\s:]+\[(\d+),\s*(\d+)\]'
                ]
                
                for pattern in resolution_patterns:
                    matches = re.findall(pattern, content, re.IGNORECASE)
                    for match in matches:
                        if isinstance(match, tuple) and len(match) == 2:
                            resolution = f"{match[0]}x{match[1]}"
                        else:
                            resolution = match
                        self.results[f'resolution_{resolution}'] += 1
                
                # Check for model variant (2b, 8b, etc.)
                if '8b' in content.lower() or '8-billion' in content.lower():
                    self.results['variant_8b'] += 1
                elif '2b' in content.lower() or '2-billion' in content.lower():
                    self.results['variant_2b'] += 1
                    
                # Check for model type
                if 'img2vid' in content.lower() or 'image-to-video' in content.lower():
                    self.results['type_img2vid'] += 1
                elif 'vid2vid' in content.lower() or 'video-to-video' in content.lower():
                    self.results['type_vid2vid'] += 1
                elif 'inpaint' in content.lower():
                    self.results['type_inpainting'] += 1
                else:
                    self.results['type_base'] += 1
                    
        except Exception as e:
            print(f"Error analyzing workflow: {e}")
    
    def search_comfyui_manager(self):
        """Check ComfyUI-Manager's model list for LTX models"""
        print("\nChecking ComfyUI-Manager model list...")
        
        urls = [
            "https://raw.githubusercontent.com/ltdrdata/ComfyUI-Manager/main/model-list.json",
            "https://raw.githubusercontent.com/ltdrdata/ComfyUI-Manager/main/custom-node-list.json"
        ]
        
        for url in urls:
            try:
                response = requests.get(url)
                if response.status_code == 200:
                    data = json.loads(response.text)
                    
                    for item in data:
                        if 'ltx' in str(item).lower() or 'lightricks' in str(item).lower():
                            # Analyze the description or filename
                            description = str(item.get('description', '')) + str(item.get('files', ''))
                            
                            # Check for resolutions
                            if '1024' in description:
                                self.results['resolution_1024x1024'] += 1
                            elif '768' in description:
                                self.results['resolution_768x768'] += 1
                            elif '512' in description:
                                self.results['resolution_512x512'] += 1
                                
                            # Check for model size
                            if '8b' in description.lower():
                                self.results['variant_8b'] += 1
                            elif '2b' in description.lower():
                                self.results['variant_2b'] += 1
                                
            except Exception as e:
                print(f"Error checking ComfyUI-Manager: {e}")
    
    def search_huggingface(self):
        """Check HuggingFace for download statistics"""
        print("\nChecking HuggingFace for LTX model popularity...")
        
        try:
            from huggingface_hub import HfApi
            api = HfApi()
            
            # Search for Lightricks models
            models = api.list_models(author="Lightricks")
            
            for model in models:
                if 'ltx' in model.modelId.lower():
                    print(f"\nModel: {model.modelId}")
                    print(f"Downloads: {model.downloads}")
                    
                    # Try to determine variant from model name
                    if '8b' in model.modelId.lower():
                        self.results['hf_variant_8b'] = model.downloads
                    elif '2b' in model.modelId.lower():
                        self.results['hf_variant_2b'] = model.downloads
                        
        except ImportError:
            print("Install huggingface_hub: pip install huggingface_hub")
        except Exception as e:
            print(f"Error checking HuggingFace: {e}")
    
    def generate_report(self):
        """Generate a summary report"""
        print("\n" + "="*60)
        print("LTX MODEL POPULARITY REPORT FOR COMFYUI")
        print("="*60)
        
        # Analyze variants
        print("\n📊 MODEL VARIANTS:")
        variant_8b = self.results.get('variant_8b', 0)
        variant_2b = self.results.get('variant_2b', 0)
        
        if variant_8b > variant_2b:
            print(f"✅ 8B model is more popular ({variant_8b} mentions vs {variant_2b})")
        else:
            print(f"✅ 2B model is more popular ({variant_2b} mentions vs {variant_8b})")
            
        # Analyze resolutions
        print("\n📐 RESOLUTIONS:")
        resolution_counts = {k: v for k, v in self.results.items() if k.startswith('resolution_')}
        if resolution_counts:
            sorted_resolutions = sorted(resolution_counts.items(), key=lambda x: x[1], reverse=True)
            for res, count in sorted_resolutions[:3]:
                resolution = res.replace('resolution_', '')
                print(f"  {resolution}: {count} mentions")
                
        # Analyze types
        print("\n🎯 MODEL TYPES:")
        type_counts = {k: v for k, v in self.results.items() if k.startswith('type_')}
        if type_counts:
            sorted_types = sorted(type_counts.items(), key=lambda x: x[1], reverse=True)
            for type_key, count in sorted_types:
                type_name = type_key.replace('type_', '')
                print(f"  {type_name}: {count} mentions")
                
        # HuggingFace data
        print("\n🤗 HUGGINGFACE DOWNLOADS:")
        if 'hf_variant_8b' in self.results:
            print(f"  8B model: {self.results['hf_variant_8b']:,} downloads")
        if 'hf_variant_2b' in self.results:
            print(f"  2B model: {self.results['hf_variant_2b']:,} downloads")
            
        # Recommendation
        print("\n🎯 RECOMMENDATION:")
        if variant_8b > variant_2b:
            recommended_variant = "8B"
        else:
            recommended_variant = "2B"
            
        if resolution_counts:
            recommended_resolution = sorted_resolutions[0][0].replace('resolution_', '')
        else:
            recommended_resolution = "1024x576 (default)"
            
        if type_counts:
            recommended_type = sorted_types[0][0].replace('type_', '')
        else:
            recommended_type = "base"
            
        print(f"\nBased on the analysis, the most popular configuration is:")
        print(f"  • Model: LTX-Video {recommended_variant}")
        print(f"  • Resolution: {recommended_resolution}")
        print(f"  • Type: {recommended_type}")

def main():
    analyzer = LTXModelAnalyzer()
    
    # Run all searches
    print("🔍 Starting LTX model popularity analysis...\n")
    
    # Search workflows
    workflows = analyzer.search_comfyui_workflows()
    print(f"Found {len(workflows)} workflow files to analyze")
    
    # Analyze each workflow
    for i, workflow in enumerate(workflows[:50]):  # Limit to first 50 to avoid rate limits
        if 'url' in workflow:
            analyzer.analyze_workflow_content(workflow['url'])
        if i % 10 == 0:
            print(f"  Analyzed {i+1} workflows...")
    
    # Check other sources
    analyzer.search_comfyui_manager()
    analyzer.search_huggingface()
    
    # Generate report
    analyzer.generate_report()

if __name__ == "__main__":
    main()