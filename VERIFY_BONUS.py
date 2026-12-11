from pathlib import Path
import hashlib,json,struct
import numpy as np,pandas as pd
from src.packed_masks import unpack_mask
r=Path(__file__).resolve().parent
table=pd.read_csv(r/'experiments/v2/compression_actual_bytes.csv')
head=struct.Struct('>4sII')
for image_id, group in table.groupby('image_id'):
    stem=Path(image_id).name; folder=r/'bonus/v2/compressed_masks'
    blob=(folder/f'{stem}.uint8').read_bytes(); _,h,w=head.unpack_from(blob)
    ref=np.frombuffer(blob[head.size:],np.uint8).reshape(h,w)
    for row in group.to_dict('records'):
        encoded=(folder/f'{stem}.{row["codec"]}').read_bytes()
        assert len(encoded)==row['encoded_file_bytes']
        header=12
        if row['codec']=='rle': header=17
        if row['codec']=='huffman':
            entries,bits=struct.unpack_from('>II',encoded,17)
            header=25
            for _ in range(entries):
                _,length=struct.unpack_from('>IH',encoded,header)
                header+=6+(length+7)//8
            assert len(encoded)-header==(bits+7)//8
        assert header==row['metadata_header_bytes']
        assert len(encoded)-header==row['payload_bytes']
        assert hashlib.sha256(ref.tobytes()).hexdigest()==row['source_mask_sha256']
        if row['codec'] in ['rle','huffman']: assert np.array_equal(ref,unpack_mask(encoded))
        if row['codec']=='bitpacked': assert np.array_equal(ref,np.unpackbits(np.frombuffer(encoded[head.size:],np.uint8))[:h*w].reshape(h,w))
v=json.loads((r/'RELEASE_VERIFICATION.json').read_text())
print(json.dumps({'status':'passed','compressed_images':table.image_id.nunique(),'serialized_files':len(table),'validation':v['validation'],'experiments_rerun':False},indent=2))
