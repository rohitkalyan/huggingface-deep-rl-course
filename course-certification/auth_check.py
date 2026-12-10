"""Report account identity without ever printing credentials."""
import json
from pathlib import Path
from huggingface_hub import HfApi, get_token

def main():
    result={'configured':bool(get_token()),'expected_username':'rohitkalyan619'}
    if result['configured']:
        try:
            who=HfApi().whoami()
            result['username']=who['name']
            result['matches_expected']=who['name']=='rohitkalyan619'
            result['token_role']=who.get('auth',{}).get('accessToken',{}).get('role','unknown')
        except Exception as error:
            result['error_type']=type(error).__name__
    path=Path(__file__).resolve().parent/'reports'/'authentication.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
